"""The lab robot's lamp on the camera flash (view "flash_beam"): bandscale's ``beam`` against the numbers in data/jai_lamp_beam.json."""
import json
from pathlib import Path

import numpy as np
import pytest

from opticalnav_sim import server

DATA = json.loads((Path(server.__file__).parent / "data" / "jai_lamp_beam.json").read_text())


def expected(right, down):
    """The pattern towards (right, down, 1), as the fit has it."""
    u, w = np.clip(right, *DATA["u_limits"]), np.clip(down, *DATA["w_limits"])
    terms = [(i, j) for i in range(5) for j in range(5 - i) if i + j]
    return float(np.exp(sum(c * u ** i * w ** j for c, (i, j) in zip(DATA["coef"], terms))))


def test_only_the_flash_gets_the_beam():
    light = '\n  <shape type="rectangle" id="{}">\n    <emitter type="area"><rgb name="radiance" value="1,1,1" /></emitter>\n  </shape>'
    text = "<scene>" + light.format("lamp_a") + light.format(server.ASSIST_PREFIX + "_light") + "\n</scene>"
    lit = server.band_lights_text(text, {}, {}, beam=True)
    assert lit.count('name="beam"') == 1 and lit.index('name="beam"') > lit.index(server.ASSIST_PREFIX)
    assert 'name="beam"' not in server.band_lights_text(text, {}, {})        # an older plugin: the scene as it was
    assert server.Look().uniforms()["flash_beam"] == 0.0 and server.Look(flash_beam=True).uniforms()["flash_beam"] == 1.0


def test_the_emitter_follows_the_measured_pattern():
    mi = pytest.importorskip("mitsuba")
    if "cuda_rgbn_polarized" not in mi.variants():
        pytest.skip("needs the RGBN build")
    import subprocess
    import sys
    code = f'''
import numpy as np, mitsuba as mi, drjit as dr
mi.set_variant("cuda_rgbn_polarized")
from opticalnav_sim import server
from opticalnav_sim.server import LAMP_BEAM
def lamp(on):
    c2w = np.eye(4); c2w[:3, 3] = (0.0, 0.0, 0.0)                     # looks along -z, x right, y up
    m = server.flash_matrix(c2w, (0.01, 0.01), 0.0)
    return mi.load_dict({{"type": "scene", "integrator": {{"type": "direct"}}, "flash": {{"type": "rectangle", "to_world": mi.ScalarTransform4f(m),
        "emitter": {{"type": "polarized_area", "radiance": {{"type": "bandscale", "nested": {{"type": "rgb", "value": 1.0}}, "nir": 1.0,
                                                           "beam": LAMP_BEAM, "beam_on": on}}}}}}}})
try:
    scenes = lamp(1.0), lamp(0.0)
except Exception as e:
    print("OLD", str(e)[:200]); raise SystemExit
for right, down in {[(0.0, 0.0), (0.3, 0.0), (-0.3, 0.0), (0.0, -0.4), (0.2, 0.2), (0.9, 0.0), (0.0, 0.9)]}:
    out = []
    for s in scenes:                                                   # the light at a point of the plane 1 m ahead
        it = dr.zeros(mi.SurfaceInteraction3f); it.p = mi.Point3f(right, -down, -1.0)
        _, weight = s.sample_emitter_direction(it, mi.Point2f(0.5, 0.5), False)
        out.append(float(np.array(weight[0, 0])[3].ravel()[0]))
    print("R", right, down, out[0] / out[1])
'''
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    if "OLD" in run.stdout:
        pytest.skip("the bandscale plugin has no beam: ninja bandscale")
    rows = [list(map(float, line.split()[1:])) for line in run.stdout.splitlines() if line.startswith("R ")]
    assert len(rows) == 7, run.stderr[-2000:]
    for right, down, ratio in rows:
        assert ratio == pytest.approx(expected(right, down), rel=1e-3), (right, down)
    assert rows[1][2] < 0.5 and rows[2][2] < 0.9                         # it does fall off to the sides
