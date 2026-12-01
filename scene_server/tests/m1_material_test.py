"""M1 item 8 (M0 review SHOULD and NOTE): negative digest tests of worker.describe_material, run INSIDE Blender
.

    M0_BLENDER=1 nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_material_test.py

The plain-Python side starts ONE laptop Blender (-t 2, nice 19, MemAvailable >= 6 GB, no other laptop Blender) with
this file as its script; inside Blender the cases below run with unittest and the exit status reports them. The
images are 4 x 4 PNGs this test writes itself into a temporary directory (synthetic colours, no photos).

Each case builds two materials that differ in ONE thing and checks digest.material_digest(describe_material(m)):
  must DIFFER: image content under the same basename (M0 digested basenames only: every skin set uses the same
    names), colour space, alpha mode, a missing file, pixels changed in memory, a generated image's colour, a value
    inside a node group, the group's operation, a colour-ramp element (position, colour) and its interpolation, an RGB
    curve point, a Value node's and an RGB node's output, a muted node, a muted link, options M0's hand list missed
    (Math clamp, Mix clamp_factor and factor_mode, Mapping vector_type, Bump invert, Normal Map convention), the
    material's displacement method and Cycles emission sampling;
  must be EQUAL: the same content at another path and image name, renamed nodes, materials, images and groups, '.001'
    suffixes, and another node creation order.
"""
import os
import sys

TESTS = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(TESTS)

try:
    import bpy  # noqa: F401
    INSIDE = True
except ImportError:
    INSIDE = False


# ===================================================================================================== inside Blender
if INSIDE:
    import shutil
    import tempfile
    import unittest

    import numpy as np

    sys.path.insert(0, SS)
    import digest as DG  # noqa: E402
    import worker as WK  # noqa: E402

    TMP = tempfile.mkdtemp(prefix='m1mat-')

    def png(path, rgba, size=4):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        im = bpy.data.images.new('tmp_png', size, size, alpha=True)
        im.pixels.foreach_set(np.tile(np.asarray(rgba, np.float32), size * size))
        im.filepath_raw, im.file_format = path, 'PNG'
        im.save()
        bpy.data.images.remove(im)
        return path

    RED = png(os.path.join(TMP, 'a', 'Face_T_Face_Basecolor.png'), (0.8, 0.1, 0.1, 1.0))
    GREEN = png(os.path.join(TMP, 'b', 'Face_T_Face_Basecolor.png'), (0.1, 0.8, 0.1, 1.0))
    RED_COPY = os.path.join(TMP, 'c', 'another_name.png')
    os.makedirs(os.path.dirname(RED_COPY))
    shutil.copyfile(RED, RED_COPY)

    def dig(m):
        return DG.material_digest(WK.describe_material(m))

    def base(name='m'):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        return m, m.node_tree, m.node_tree.nodes['Principled BSDF']

    def with_image(path, name='m', img_name=None):
        m, nt, bsdf = base(name)
        tex = nt.nodes.new('ShaderNodeTexImage')
        tex.image = bpy.data.images.load(path, check_existing=False)
        if img_name:
            tex.image.name = img_name
        nt.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
        return m, tex

    def with_node(kind, setup=None, sock_out=0, to='Roughness'):
        m, nt, bsdf = base()
        n = nt.nodes.new(kind)
        if setup:
            setup(n)
        nt.links.new(n.outputs[sock_out], bsdf.inputs[to])
        return m, n

    def with_group(value=0.5, op='MULTIPLY', gname='grp'):
        g = bpy.data.node_groups.new(gname, 'ShaderNodeTree')
        g.interface.new_socket('In', in_out='INPUT', socket_type='NodeSocketFloat')
        g.interface.new_socket('Out', in_out='OUTPUT', socket_type='NodeSocketFloat')
        gi, go = g.nodes.new('NodeGroupInput'), g.nodes.new('NodeGroupOutput')
        mth = g.nodes.new('ShaderNodeMath')
        mth.operation = op
        mth.inputs[1].default_value = value
        g.links.new(gi.outputs[0], mth.inputs[0])
        g.links.new(mth.outputs[0], go.inputs[0])
        m, nt, bsdf = base()
        gn = nt.nodes.new('ShaderNodeGroup')
        gn.node_tree = g
        gn.inputs[0].default_value = 0.7
        nt.links.new(gn.outputs[0], bsdf.inputs['Roughness'])
        return m, g

    class MaterialDigest(unittest.TestCase):
        def differ(self, a, b, what):
            self.assertNotEqual(dig(a), dig(b), what)

        def same(self, a, b, what):
            self.assertEqual(dig(a), dig(b), what)

        # ---- images
        def test_image_content_not_basename(self):
            a, ta = with_image(RED)
            b, tb = with_image(GREEN)
            self.assertEqual(os.path.basename(ta.image.filepath), os.path.basename(tb.image.filepath))
            self.differ(a, b, 'same basename, other pixels: M0 gave these one digest')

        def test_same_content_other_path_and_names(self):
            a, _ = with_image(RED, name='skin', img_name='Face_T_Face_Basecolor.png')
            b, _ = with_image(RED_COPY, name='skin.001', img_name='renamed.001')
            self.same(a, b, 'the same bytes elsewhere, under other names')

        def test_colour_space_and_alpha_mode(self):
            a, _ = with_image(RED)
            b, tb = with_image(RED)
            tb.image.colorspace_settings.name = 'Non-Color'
            self.differ(a, b, 'colour space')
            c, tc = with_image(RED)
            tc.image.alpha_mode = 'CHANNEL_PACKED' if tc.image.alpha_mode != 'CHANNEL_PACKED' else 'STRAIGHT'
            self.differ(a, c, 'alpha mode')

        def test_missing_file(self):
            a, _ = with_image(RED)
            b, tb = with_image(RED)
            tb.image.filepath = os.path.join(TMP, 'gone', 'Face_T_Face_Basecolor.png')
            self.differ(a, b, 'a missing file is not the file')

        def test_pixels_changed_in_memory(self):
            a, _ = with_image(RED)
            b, tb = with_image(RED)
            px = np.empty(len(tb.image.pixels), np.float32)
            tb.image.pixels.foreach_get(px)
            px[0] = 0.5
            tb.image.pixels.foreach_set(px)
            self.assertTrue(tb.image.is_dirty)
            self.differ(a, b, 'pixels changed in memory, file unchanged')
            c, tc = with_image(RED)
            tc.image.pixels.foreach_set(px)
            self.same(b, c, 'the same pixels changed the same way')

        def test_generated_images(self):
            m1, nt1, b1 = base()
            t1 = nt1.nodes.new('ShaderNodeTexImage')
            t1.image = bpy.data.images.new('g1', 4, 4)
            t1.image.generated_color = (0.2, 0.3, 0.4, 1.0)
            m2, nt2, b2 = base()
            t2 = nt2.nodes.new('ShaderNodeTexImage')
            t2.image = bpy.data.images.new('g2', 4, 4)
            t2.image.generated_color = (0.2, 0.3, 0.5, 1.0)
            self.differ(m1, m2, 'generated colour')

        # ---- node groups
        def test_node_group_contents(self):
            a, ga = with_group(0.5)
            b, gb = with_group(0.6)
            self.differ(a, b, 'a value inside the group (M0 digested only its node count)')
            c, gc = with_group(0.5, op='ADD')
            self.differ(a, c, 'the operation inside the group')
            d, gd = with_group(0.5, gname='other_name')
            self.same(a, d, 'a renamed group')

        # ---- ramps and curves
        def test_colour_ramp(self):
            def ramp(pos=0.3, col=(1.0, 0.0, 0.0, 1.0), interp='LINEAR'):
                def setup(n):
                    n.color_ramp.elements[0].position = pos
                    n.color_ramp.elements[0].color = col
                    n.color_ramp.interpolation = interp
                return with_node('ShaderNodeValToRGB', setup, to='Base Color')[0]
            a = ramp()
            self.differ(a, ramp(pos=0.35), 'ramp element position')
            self.differ(a, ramp(col=(0.0, 1.0, 0.0, 1.0)), 'ramp element colour')
            self.differ(a, ramp(interp='CONSTANT'), 'ramp interpolation')
            self.same(a, ramp(), 'the same ramp')

        def test_rgb_curve(self):
            def curve(y=0.25):
                def setup(n):
                    c = n.mapping.curves[3]
                    c.points.new(0.5, y)
                    n.mapping.update()
                return with_node('ShaderNodeRGBCurve', setup, to='Base Color')[0]
            self.differ(curve(0.25), curve(0.3), 'a curve point')
            self.same(curve(0.25), curve(0.25), 'the same curve')

        # ---- values on outputs
        def test_value_and_rgb_outputs(self):
            def val(v):
                return with_node('ShaderNodeValue', lambda n: setattr(n.outputs[0], 'default_value', v))[0]
            self.differ(val(0.2), val(0.3), 'a Value node keeps its value on its output')

            def rgb(c):
                return with_node('ShaderNodeRGB', lambda n: setattr(n.outputs[0], 'default_value', c),
                                 to='Base Color')[0]
            self.differ(rgb((0.1, 0.2, 0.3, 1.0)), rgb((0.1, 0.2, 0.4, 1.0)), 'an RGB node')

        # ---- mute
        def test_muted_node_and_link(self):
            a, na = with_node('ShaderNodeMath')
            b, nb = with_node('ShaderNodeMath')
            nb.mute = True
            self.differ(a, b, 'a muted node')
            c, nc = with_node('ShaderNodeMath')
            for ln in c.node_tree.links:
                if ln.from_node == nc:
                    ln.is_muted = True
            self.differ(a, c, 'a muted link')

        # ---- options M0's hand list missed
        def test_options_m0_missed(self):
            cases = [('ShaderNodeMath', lambda n: setattr(n, 'use_clamp', True), 0, 'Roughness'),
                     ('ShaderNodeMix', lambda n: setattr(n, 'clamp_factor', not n.clamp_factor), 0, 'Roughness'),
                     ('ShaderNodeMix', lambda n: (setattr(n, 'data_type', 'VECTOR'),
                                                  setattr(n, 'factor_mode', 'NON_UNIFORM')), 1, 'Normal'),
                     ('ShaderNodeMapping', lambda n: setattr(n, 'vector_type', 'TEXTURE'), 0, 'Normal'),
                     ('ShaderNodeBump', lambda n: setattr(n, 'invert', True), 0, 'Normal'),
                     ('ShaderNodeNormalMap', lambda n: setattr(n, 'convention', 'DIRECTX'), 0, 'Normal')]
            for kind, change, out, to in cases:
                if kind == 'ShaderNodeMix' and out == 1:
                    a = with_node(kind, lambda n: setattr(n, 'data_type', 'VECTOR'), out, to)[0]
                else:
                    a = with_node(kind, None, out, to)[0]
                b = with_node(kind, change, out, to)[0]
                self.differ(a, b, kind)

        # ---- the material's own settings
        def test_material_settings(self):
            a, _, _ = base()
            b, _, _ = base()
            b.displacement_method = 'BOTH' if a.displacement_method != 'BOTH' else 'BUMP'
            self.differ(a, b, 'displacement method')
            c, _, _ = base()
            c.cycles.emission_sampling = 'NONE' if c.cycles.emission_sampling != 'NONE' else 'AUTO'
            self.differ(a, c, 'Cycles emission sampling')

        # ---- names and order never enter
        def test_names_and_order(self):
            def build(order, names):
                m, nt, bsdf = base(names[0])
                made = {}
                for kind in order:
                    n = nt.nodes.new(kind)
                    n.name = names[1] + kind
                    made[kind] = n
                made['ShaderNodeMath'].inputs[1].default_value = 0.25
                nt.links.new(made['ShaderNodeValue'].outputs[0], made['ShaderNodeMath'].inputs[0])
                nt.links.new(made['ShaderNodeMath'].outputs[0], bsdf.inputs['Roughness'])
                return m
            a = build(['ShaderNodeValue', 'ShaderNodeMath'], ('skin', 'n_'))
            b = build(['ShaderNodeMath', 'ShaderNodeValue'], ('skin.001', 'other_'))
            self.same(a, b, 'another creation order and other names')

        def test_describe_never_holds_a_path_or_name(self):
            m, _ = with_image(RED, name='secret_material_name', img_name='secret_image_name')
            text = str(WK.describe_material(m))
            for s in ('secret_material_name', 'secret_image_name', TMP, 'Face_T_Face_Basecolor'):
                self.assertNotIn(s, text)

    def main_inside():
        res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(MaterialDigest))
        shutil.rmtree(TMP, ignore_errors=True)
        print('@@M1_MATERIAL@@', res.testsRun, len(res.failures) + len(res.errors), flush=True)
        if not res.wasSuccessful():
            raise SystemExit(1)

    main_inside()


# ===================================================================================================== plain Python
else:
    import subprocess
    import unittest

    sys.path.insert(0, TESTS)
    from m0_common import B, BLENDER_OK  # noqa: E402
    from m0_worker_test import slot_free  # noqa: E402

    @unittest.skipUnless(BLENDER_OK, 'needs Blender 5.2.3: set M0_BLENDER=1 and $CHARGEN_BLENDER (one Blender at '
                                     'a time, -t 2, nice 19)')
    class MaterialDigestInBlender(unittest.TestCase):
        def test_in_blender(self):
            ok, why = slot_free()
            if not ok:
                self.skipTest(f'laptop Blender slot busy ({why})')
            cmd = ['nice', '-n', '19', B.BLENDER, '-b', '--factory-startup', '--offline-mode', '-t', '2',
                   '--python-exit-code', '1', '-P', os.path.abspath(__file__)]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                               env=B.worker_environment(os.environ))
            out = r.stdout + r.stderr
            tail = '\n'.join(ln for ln in out.splitlines() if ' ... ' in ln or 'Error' in ln or '@@' in ln)
            print('\n' + tail[-4000:], flush=True)
            self.assertEqual(r.returncode, 0, out[-4000:])
            self.assertIn('@@M1_MATERIAL@@', out)

    if __name__ == '__main__':
        unittest.main()
