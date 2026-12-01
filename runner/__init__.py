"""runner/: stream G's episode runner (BUILD_PLAN 1.7, M4). P24a: the step API and the episode loop.

    link.py       SceneLink: one fresh scene-server process per episode, driven over its control socket (exit 4)
    scene_proc.py the episode process's entry: scene_server/episode.py's Episode, unchanged, with the runner's ops
                  attached (the S73 call log, labelled cells, the world report, the 120 s cell timeout)
    episode.py    RunConfig, RealSession (r2/drive.py's Episode on the real server), StepEpisode (TS13's step API),
                  run_episode (the loop) and RealSource (the rollout pump's source)

runner/ is a package: import it as runner.episode with the repository root on sys.path. scene_proc.py runs as a
script in its own process and imports nothing from this package.
"""
