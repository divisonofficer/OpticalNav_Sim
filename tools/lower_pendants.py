"""GYEONGGI14_03_r053: the 14 pendant area lights sit inside lamps closed below by a white metal disc (so in the .blend too): moved 5 mm
under the lamp, at 0.0975 of their power (same mean brightness over five views). python3 lower_pendants.py <scene dir> writes base.xml; run once,
again after a new conversion. The file before is kept as base.xml.before_pendants."""
import re, shutil, sys
from pathlib import Path
import numpy as np
D, F = Path(sys.argv[1]), 0.09748613
x = D / "base.xml"; t = x.read_text(); keep = D / "base.xml.before_pendants"
assert not keep.exists(), "already done"
rim = {}
for a in re.finditer(r'<shape type="ply" id="r049_pendant_lamp_(\d+)__part_\d+">.*?value="([^"]+\.ply)"', t, re.S):
    h, _, d = (D / a.group(2)).read_bytes().partition(b"end_header\n"); h = h.decode()
    n, p = int(re.search(r"element vertex (\d+)", h).group(1)), re.findall(r"property (\w+) (\w+)", h.split("element face")[0])
    assert all(q[0] == "float" for q in p)
    rim[a.group(1)] = min(rim.get(a.group(1), 9.0), float(np.frombuffer(d, "<f4", n * len(p)).reshape(n, -1)[:, 1].min()))
L, done = t.split("\n"), 0
for i, l in enumerate(L):
    g = re.search(r'"id":"light_hidden_spec_\d+_r049_pendant_light_(\d+)"', l) if "opticalnav-obj:" in l else None
    if not g: continue
    k = re.search(r'"base_height_m":([\d.]+)', l).group(1); new = rim[g.group(1)] - .005
    assert l.count(k) == 2 and l.count('"energy":420.0') == 1 and 0 < float(k) - new < .08
    L[i] = l.replace(k, f"{new:.6f}").replace('"energy":420.0', f'"energy":{420 * F:.4f}').replace('"emitter_radiance":[11.5,9.43,6.67]', '"emitter_radiance":[%.5f,%.5f,%.5f]' % (11.5 * F, 9.43 * F, 6.67 * F))
    for j in range(i + 1, i + 12):
        m = re.search(r'<translate x="[^"]*" y="([^"]*)"', L[j])
        if m: L[j] = L[j].replace(f'y="{m.group(1)}"', f'y="{float(m.group(1)) + new - float(k):.6f}"')
        if 'value="11.50000 9.43000 6.67000"' in L[j]:
            L[j] = L[j].replace("11.50000 9.43000 6.67000", "%.5f %.5f %.5f" % (11.5 * F, 9.43 * F, 6.67 * F)); done += 1; break
assert done == 14, done
shutil.copy2(x, keep); tmp = D / "base.xml.new"; tmp.write_text("\n".join(L)); tmp.replace(x); print(done, "lights changed")
