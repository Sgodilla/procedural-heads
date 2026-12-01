"""GATE C rehearsal (the fitter round): the reference photos of a draw folder (the varied people), as Round
A rendered them (r3a_render.run with the drawn poses, tier P2, the MetaHuman template), on the laptop under the Blender
lock (the caller holds it). Laptop rehearsal only: the pooled mean is not rendered again (the same DEV override as
tools/r3b/laptop/b_driver.py's render step: pool_folder_problems is passed for the Round A pool folder, rendered on a
box GPU), so nothing here is for a production stage.

    <python> -I -B reh_render.py TREE DRAW OUT DEVICE
"""
import json
import os
import sys

TREE, DRAW, OUT, DEVICE = sys.argv[1:5]
STAGE = '/data/chargen_data/agent_tmp/r3b/b/stage_ra_dev'
POOL_DIR = '/data/chargen_data/agent_tmp/rounda/prod/pull_refs/pool_start'


def main():
    sys.path.insert(0, os.path.join(TREE, 'runner'))
    import r3a_render as Rr
    Rr.pool_folder_problems = lambda *a, **k: ([], {'fitter_rehearsal': 'DEV OVERRIDE: the pooled mean is not '
                                                                        're-rendered for this laptop rehearsal'})
    sm, rows = Rr.run(os.path.join(DRAW, 'manifest.json'), os.path.join(STAGE, 'pool', 'pool_mean_state.json'), OUT,
                      device=DEVICE, tier='P2', threads=6, template='mh:' + os.path.join(STAGE, 'template', 'mh01'),
                      skip_pool=POOL_DIR, reuse=20, pose_draw=True)
    print(json.dumps({'n_images': sm['n_images'], 'people': len(sm['people']),
                      'timings_s': {k: v['total_s'] for k, v in sm['timings'].items()}}))


if __name__ == '__main__':
    main()
