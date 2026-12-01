"""train1: the live machine's hourly price and creation time from my own state file, as shell assignments (nothing else is read or printed)."""
import json, os
s = json.load(open(os.path.expanduser('~/.local/state/chargen/train1/vb_state.json')))
assert s.get('id') and not s.get('deleted'), 'no live machine recorded'
print(f"DPH={float(s['dph']):.4f}; CREATED={float(s['created_at']):.0f}")
