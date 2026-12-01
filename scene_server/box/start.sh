#!/bin/bash
# P22 box start (PREREG_P22 section 3.2): the root entry. L1a runs it as root after its setup steps (pip, model
# download), once per box start:
#     bash /opt/chargen/code/scene_server/box/start.sh --slots K -- RUNNER ARG...
# It re-executes start_box.py under `env -i` with a fixed PATH; every check, the drop of root and the exit codes
# (section 5.5: 0 ok, 1 self-test, 2 usage, 3 host, 4 budget, 5 identities, 6 layout, 7 keepers, 8 scrub, 9 a root
# process left) are start_box.py's. Nothing here reads or prints an environment value.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin LANG=C.UTF-8 \
    /usr/bin/python3 -I -B "$HERE/start_box.py" --code /opt/chargen/code --agent /opt/chargen/agent \
    --manifest /opt/chargen/agent/MANIFEST.json --python /usr/bin/python3 "$@"
