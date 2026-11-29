"""Transfer success (40 fresh trials) at the map points that looked best. Exploratory."""
import pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rc_lab.agents.kick import Ag2SAgent  # noqa: E402
from rc_lab.agents.link_learning import transfer_success  # noqa: E402

POINTS = [(202, "hard", 0.1, 6.0), (201, "hard", 0.1, 4.0), (202, "hard", 0.1, 4.0), (202, "soft", 0.1, 4.0),
          (202, "soft", 1.0, 6.0), (200, "hard", 0.1, 2.0), (202, "hard", 1.0, 4.0), (200, "hard", 1.0, 4.0)]
for s, mode, vm, g in POINTS:
    a = Ag2SAgent(seed=s, loop_gain=1.0, sensor_gain=3.0, v_max=vm, link_mode=mode)
    a.g = np.full(6, g)
    print(f"wiring {s} {mode} {vm:g} V gain {g:g}: transfer success {transfer_success(a, 9000 + s):.2f}", flush=True)
