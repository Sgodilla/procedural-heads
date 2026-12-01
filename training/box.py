"""train1: one rented box through the worktree's bench/vastbox.py (its key handling, journal, timers, licence guard)."""
import importlib.util, json, os, subprocess, sys, time, urllib.parse
WT = os.path.expandvars('${CHARGEN_REPO}_wt/r3b')    # v2: the R3b tree (vastbox.py byte-equal; its licence list allows the R3b pictures, lane a)
VASTBOX = os.path.join(WT, 'bench', 'vastbox.py')
PY = os.path.expanduser('~/venvs/chargen-tools/bin/python')
STATE = os.path.expanduser('~/.local/state/chargen/train1')
ENV = dict(os.environ, VASTBOX_STATE=os.path.join(STATE, 'vb_state.json'), VASTBOX_LOG=os.path.join(STATE, 'vb.log'),
           VASTBOX_JOURNAL=os.path.join(STATE, 'vb_boxes.jsonl'), VASTBOX_SSH_KEY=os.environ.get('CHARGEN_SSH_KEY') or os.path.expanduser('~/.ssh/id_ed25519'))
MIN_OFFER_H = float(os.environ.get('TRAIN1_MIN_OFFER_H', 8))      # v3: 16 (a 10-12 h job); Round A: 24
DISK = int(os.environ.get('TRAIN1_DISK', 40))                     # GB; Round A: 80 (pictures twice while unpacking, the model, about 10 adapters)
MIN_RAM_MB = int(os.environ.get('TRAIN1_MIN_RAM_MB', 48000))      # Round A: 64000 (the picture cache takes a third of the container's memory)
SKIP_GEO = tuple(x for x in os.environ.get('TRAIN1_SKIP_GEO', '').split(',') if x)   # e.g. 'CN': hosts that cannot reach the model's download site


def need_vastbox():
    """Every box call goes through bench/vastbox.py, which this repository does not ship: a clear stop without it."""
    if not os.path.isfile(VASTBOX):
        sys.exit('box.py: needs bench/vastbox.py (the box-rental tool), which this repository does not ship')
    return VASTBOX


def api_mod():
    os.environ.update({k: ENV[k] for k in ('VASTBOX_STATE', 'VASTBOX_LOG', 'VASTBOX_JOURNAL', 'VASTBOX_SSH_KEY')})
    spec = importlib.util.spec_from_file_location('train1_vastbox', VASTBOX)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def state():
    try:
        return json.load(open(ENV['VASTBOX_STATE']))
    except (OSError, ValueError):
        return {}


def offers(V, gpu, max_dph, disk):
    q = {'gpu_name': {'eq': gpu}, 'num_gpus': {'eq': 1}, 'rentable': {'eq': True}, 'verified': {'eq': True},
         'reliability2': {'gte': 0.97}, 'cuda_max_good': {'gte': 13.2}, 'disk_space': {'gte': disk}, 'inet_down': {'gte': 500},
         'cpu_cores_effective': {'gte': 16}, 'cpu_ram': {'gte': MIN_RAM_MB}, 'dph_total': {'lte': max_dph},
         'order': [['dph_total', 'asc']], 'type': 'on-demand', 'limit': 64}
    return V.api('GET', '/bundles/?q=' + urllib.parse.quote(json.dumps(q))).get('offers', [])


def main():
    c = sys.argv[1]
    need_vastbox()
    if c == 'offers':
        V = api_mod()
        for gpu in sys.argv[2:] or ['RTX 5090', 'RTX 4090', 'RTX 3090']:
            got = [o for o in offers(V, gpu, 1.2, DISK) if not str(o.get('geolocation') or '').endswith(SKIP_GEO or ('\0',))]
            ok = [o for o in got if o.get('duration') is not None and float(o['duration']) >= MIN_OFFER_H * 3600]
            print(gpu, len(got), 'offers;', len(ok), f'stay >= {MIN_OFFER_H} h; cheapest:',
                  [(o['id'], o.get('machine_id'), round(o['dph_total'], 3), round(float(o['duration']) / 3600, 1), o.get('geolocation'),
                    o.get('gpu_ram')) for o in ok[:4]])
    elif c == 'rent':
        gpu, max_dph, deadline_min = sys.argv[2], sys.argv[3], sys.argv[4]
        V = api_mod()
        st = state()
        assert not (st.get('id') and not st.get('deleted')), 'a live box is recorded'
        excl = {}
        for _ in range(3):
            for o in offers(V, gpu, float(max_dph), DISK):
                if SKIP_GEO and str(o.get('geolocation') or '').endswith(SKIP_GEO) and o.get('machine_id') is not None:
                    excl[str(o['machine_id'])] = {'category': 'TRAIN1_CHOICE', 'why': ['host region skipped by train1 for this rent']}
                if o.get('machine_id') is not None and (o.get('duration') is None or float(o['duration']) < MIN_OFFER_H * 3600):
                    excl[str(o['machine_id'])] = {'category': 'OFFER_ENDS_SOON', 'why': ['short offer']}
        for m in (os.environ.get('TRAIN1_EXCLUDE_MACHINES') or '').split(','):      # my own choice of hosts (e.g. no Hugging Face reach)
            if m.strip():
                excl[m.strip()] = {'category': 'TRAIN1_CHOICE', 'why': ['excluded by train1 for this rent']}
        ex = os.path.join(STATE, 'exclude_this_rent.json')
        json.dump({'machines': excl}, open(ex, 'w'))
        print('excluded machines (short offers, skipped regions, my own list):', len(excl), flush=True)
        p = subprocess.Popen([PY, '-I', VASTBOX, 'create', '--gpu', gpu, '--max-dph', max_dph, '--disk', str(DISK), '--deadline-min',
                              deadline_min, '--label', 'chargen-train1', '--tries', '2', '--exclude-machines', ex],
                             env=ENV, stdin=subprocess.DEVNULL, start_new_session=True)
        sys.exit(p.wait())
    elif c == 'offer_end':
        V = api_mod()
        end = V.inst(state()['id']).get('end_date')
        print('offer ends in min:', None if end is None else round((float(end) - time.time()) / 60))
    else:                                           # ssh / put / get / status / extend / delete: straight through
        sys.exit(subprocess.run([PY, '-I', VASTBOX, *sys.argv[1:]], env=ENV, stdin=subprocess.DEVNULL).returncode)


if __name__ == '__main__':
    main()
