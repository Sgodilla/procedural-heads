"""The skin library sets a lean box (one fetched on demand, without the whole library) needs BEFORE its builds start
(the runner's lesson, 30 Nov 2026: start skins 65/87 and target skins 70/71 were not on the box, so two builds
stopped at the start and two final steps failed; the paint kit needs library skin 0). The NEED relay fetches only what
the model asks for during a build; these three are read by the runner itself, so they go first:
  start   each item's start skin: scene_server/episode.start_calls(item start seed, task id) (the tree's own draw)
  target  each item's own skin (its oracle truth: skin.set_texture index, skin.set_tone tone): the final step renders
          the target with it
  paint   library skin 0, every tone folder (the paint kit's base set)
Prints one line per set (i<index>/<folder>), sorted, then a count line. Plain python3 of the tree, no data files.
    python3 -I -B lean_skins.py TREE ITEMS.jsonl [ITEMS.jsonl ...]"""
import json
import os
import sys


def main():
    tree, files = sys.argv[1], sys.argv[2:]
    for p in (os.path.join(tree, 'scene_server'), tree):
        sys.path.insert(0, p)
    import episode as EP
    from prim import skin as SK, skinlib as SL
    need = {}

    def add(index, tone, why):
        key = f'i{int(index):03d}/{SK.tone_folder(tone)}'
        need.setdefault(key, set()).add(why)

    n = 0
    for f in files:
        for ln in open(f):
            it = json.loads(ln)
            if it.get('kind') != 'full' or not isinstance(it.get('start'), dict):
                continue
            n += 1
            calls, _rec = EP.start_calls(it['start']['seed'], it['task_id'], (), built=('skin', 'eyes', 'env'))
            kw = {name: a for name, a in calls}
            add(kw['skin.set_texture']['index'], kw['skin.set_tone']['tone'], 'start')
            truth = dict((name, a) for name, a in ((it.get('oracle') or {}).get('truth') or {}).get('skin') or [])
            if 'skin.set_texture' in truth and 'skin.set_tone' in truth:
                add(truth['skin.set_texture']['index'], truth['skin.set_tone']['tone'], 'target')
    for folder in SL.FOLDERS:
        need.setdefault(f'i000/{folder}', set()).add('paint')
    for k in sorted(need):
        print(k, ','.join(sorted(need[k])))
    print(f'items {n} | sets {len(need)} (start {sum("start" in v for v in need.values())}, target '
          f'{sum("target" in v for v in need.values())}, paint {sum("paint" in v for v in need.values())})')


if __name__ == '__main__':
    main()
