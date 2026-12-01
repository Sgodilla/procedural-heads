"""Run the scene server's M0 and M1 laptop tests.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_run.py \
        [-k SUBSTR] [--blender] [--json OUT]

Plain Python: M0's four files (m0_run.PLAIN) and M1's (m1_item8_test, m1_fresh_rebuild_test, m1_face_v2_test,
m1_face_v21_test, m1_compare_test, m1_box_a1_test, m1_start_v21_test, m1_placed_fit_test,
m1_placed_mix_test, m1_skin_pure_test, m1_p1_face_test, m1_skinlib_test, m1_skin_cache_test, m1_skin_start_test,
m1_skin_find_test, m1_skin_backend_test, m1_skin_worker_test (its Blender cases run under --blender only),
m1_eyes_pure_test, m1_eyes_backend_test, and P4's m1_camera_pure_test, m1_h3_camera_test;
P3's m1_env_pure_test, m1_env_fetch_test, m1_hdri_rule_test, m1_h3_env_test, m1_env_cache_test, m1_env_worker_plain_test, m1_env_pin_main_test, m1_env_start_test; P3's Blender-side m1_env_worker_test runs by its
own command, under a hold).
--blender adds the Blender files (M0_BLENDER=1; laptop rules: one Blender at a time, -t 2, nice 19, MemAvailable
>= 6 GB; a busy slot skips): m0_worker_test, m1_worker_test, m1_material_test, m1_eyes_blender_test, m1_camera_test. The box-only drivers (m1_ab_digest, m0_gate)
are not tests and do not run here. Exit status 0 when every test passes (skips allowed).
"""
import os
import sys

TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TESTS)
sys.dont_write_bytecode = True

import m0_run  # noqa: E402  (no numpy import: m0_common still loads first, inside main)

M1_PLAIN = ('m1_item8_test', 'm1_fresh_rebuild_test', 'm1_face_v2_test', 'm1_face_v21_test', 'm1_compare_test',
            'm1_box_a1_test', 'm1_start_v21_test', 'm1_placed_fit_test', 'm1_placed_mix_test', 'm1_skin_pure_test',
            'm1_p1_face_test', 'm1_skinlib_test', 'm1_skin_cache_test', 'm1_skin_start_test', 'm1_skin_find_test',
            'm1_skin_backend_test', 'm1_skin_worker_test', 'm1_eyes_pure_test',
            'm1_eyes_backend_test', 'm1_state_cue_test', 'm1_bundle_guard_test', 'm1_camera_pure_test',
            'm1_h3_camera_test', 'm1_fit_iris_test', 'm1_env_pure_test', 'm1_env_fetch_test',
            'm1_hdri_rule_test', 'm1_h3_env_test', 'm1_env_backend_test', 'm1_env_cache_test',
            'm1_env_worker_plain_test', 'm1_env_pin_main_test', 'm1_env_start_test')
BLENDER = ('m0_worker_test', 'm1_worker_test', 'm1_material_test', 'm1_eyes_blender_test', 'm1_camera_test')


def main(argv=None):
    m0_run.PLAIN = tuple(m0_run.PLAIN) + M1_PLAIN
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--blender' in argv:
        os.environ['M0_BLENDER'] = '1'
        argv.remove('--blender')
        m0_run.PLAIN = m0_run.PLAIN + BLENDER
    return m0_run.main(argv)


if __name__ == '__main__':
    sys.exit(main())
