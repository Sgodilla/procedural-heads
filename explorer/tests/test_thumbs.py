"""The offline thumbnailer on made-up pictures. It needs Pillow, so run it with the Python the config names as
thumb_python (the server's own Python has none and skips these): <venv python> -I -B explorer/tests/test_thumbs.py"""
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # run as a script

try:
    from PIL import Image
except ImportError:                                    # the standard-library Python: nothing to test here
    Image = None

from explorer import thumbs


@unittest.skipIf(Image is None, 'Pillow is not installed in this Python')
class Thumbs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='explorer_test_')
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.src = os.path.join(self.tmp, 'a.png')
        Image.new('RGB', (768, 1024), (120, 90, 70)).save(self.src)

    def job(self, name, w, src=None):
        return {'src': src or self.src, 'dst': os.path.join(self.tmp, 'cache', 'thumbs', name), 'w': w}

    def test_sizes_and_keep(self):
        s, m, big = self.job('s.jpg', 160), self.job('m.jpg', 400), self.job('big.jpg', 4000)
        self.assertTrue(thumbs.make(s) and thumbs.make(m) and thumbs.make(big))
        with Image.open(s['dst']) as a, Image.open(m['dst']) as b, Image.open(big['dst']) as c:
            self.assertEqual((a.size, b.size, c.size, a.format), ((160, 213), (400, 533), (768, 1024), 'JPEG'))
        before = os.stat(s['dst']).st_mtime_ns
        self.assertFalse(thumbs.make(s))                                     # an existing copy is kept
        self.assertEqual(os.stat(s['dst']).st_mtime_ns, before)
        self.assertEqual(sorted(os.listdir(os.path.dirname(s['dst']))), ['big.jpg', 'm.jpg', 's.jpg'])   # no .tmp left

    def test_colour_check(self):
        """Green or teal on the face is counted; skin, the eyes and the background are not."""
        from PIL import ImageDraw
        skin = Image.new('RGB', (768, 1024), (190, 140, 115))
        self.assertEqual(thumbs.colour_check(skin)['teal_px'], 0)
        self.assertGreater(thumbs.colour_check(skin)['face_px'], 30000)
        im = skin.copy()
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, 767, 120), fill=(40, 170, 90))                    # green background above the head
        d.rectangle((0, 520, 767, 1023), fill=(20, 150, 150))                # teal below the chin
        d.ellipse((330, 300, 370, 325), fill=(40, 160, 120))                 # a green iris, inside the left eye
        self.assertEqual(thumbs.colour_check(im)['teal_px'], 0)
        d.rectangle((370, 180, 399, 199), fill=(30, 170, 160))               # a teal patch on the forehead
        c = thumbs.colour_check(im)
        self.assertEqual(c['teal_px'], 30 * 20)
        d.rectangle((400, 380, 419, 389), fill=(200, 60, 50))                # red is not what this test looks for
        self.assertEqual(thumbs.colour_check(im)['teal_px'], 600)
        src = os.path.join(self.tmp, 'scene1.png')
        im.save(src)
        job = dict(self.job('m.jpg', 400, src), check=os.path.join(self.tmp, 'cache', 'thumbs', 'm.check.json'))
        self.assertTrue(thumbs.make(job))
        with open(job['check']) as f:
            got = json.load(f)
        self.assertEqual((got['teal_px'], got['face_px'], got['schema']), (600, c['face_px'], 'explorer_colour_check/1'))
        self.assertFalse(thumbs.make(job))                                   # both files are there: nothing to do
        os.remove(job['check'])
        before = os.stat(job['dst']).st_mtime_ns
        self.assertTrue(thumbs.make(job))                                    # the copy is kept, the test is redone
        self.assertEqual(os.stat(job['dst']).st_mtime_ns, before)
        self.assertTrue(os.path.exists(job['check']))

    def test_a_bad_picture_fails_alone(self):
        bad = os.path.join(self.tmp, 'bad.png')
        with open(bad, 'wb') as f:
            f.write(b'not a picture')
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = thumbs.run([self.job('x.jpg', 160, bad), self.job('y.jpg', 160, os.path.join(self.tmp, 'none.png')),
                             self.job('ok.jpg', 160)])
        self.assertEqual(rc, 1)
        self.assertIn('3 asked, 1 written, 2 failed', out.getvalue())
        self.assertNotIn(self.tmp, err.getvalue())                           # no path in the log
        self.assertEqual(os.listdir(os.path.join(self.tmp, 'cache', 'thumbs')), ['ok.jpg'])


if __name__ == '__main__':
    unittest.main()
