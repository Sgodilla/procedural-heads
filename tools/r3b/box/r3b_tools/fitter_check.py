"""Fitter data run fv1: the box's check of measure.face_fit's two files BEFORE any build stream starts.
  $CHARGEN_MEASURE_PYTHON -I -B fitter_check.py TREE
CHARGEN_FITTER_DIR must be set (on a box the laptop's default folder does not exist; without the files every build's
face_fit answers 'a missing input' and the build goes on WITHOUT a fitted shape: the data would be the old recipe's).
Loads both files through the served measure's own loader (pins checked) and prints one line. Exit 1 on any problem.
fit.4: also measure.hair's constants (hair_read_v1.json, same folder; without it every build's hair read
answers 'a missing input' and the build lists its styles by the fit.3 words instead); fit.5 (the same day): and the
tight-hair length read's (hair_len_v1.json, same folder; without it measure.hair answers 'a missing input' too)."""
import os
import sys

tree = sys.argv[1]
d = os.environ.get('CHARGEN_FITTER_DIR')
if not d or not os.path.isdir(d):
    print('FITTER CHECK FAILED: CHARGEN_FITTER_DIR is not set to a folder on this machine')
    sys.exit(1)
sys.path.insert(0, tree)
from scene_server.measure import face_fit_body as FB  # noqa: E402
from scene_server.measure import hair_read_body as HB  # noqa: E402
try:
    model, calib = FB.assets()
    hair = HB.assets()
    HB.assets_len()
except Exception as e:                                   # noqa: BLE001 - any failure is a refusal
    print(f'FITTER CHECK FAILED: {type(e).__name__}: {str(e)[:200]}')
    sys.exit(1)
print(f'FITTER CHECK OK: {", ".join(f"{n} {p}" for n, p in list(FB.PINS.values()) + [HB.PIN, HB.PIN_LEN])} in {d}; K={model.K}; '
      f'hair read yaw max {hair["yaw_max_deg"]:g}')
