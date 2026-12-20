"""A Falcor scene dir with block-compressed textures (DDS, nvtt's nvcompress): less VRAM for the same scene.
NIR maps (one channel) -> BC4; everything else -> BC7 (or BC1 with mode bc1). The rest of the scene is symlinked.
Usage: python compress_tex.py <falcor scene dir> <out dir> [bc7|bc1]"""
import sys, os, json, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
SRC, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]); MODE = sys.argv[3] if len(sys.argv) > 3 else "bc7"
NV = Path("/tmp/claude-0/s/291680619947/scratchpad/nvtt")
(OUT / "tex").mkdir(parents=True, exist_ok=True)
for f in SRC.iterdir():
    if f.name not in ("tex", "falcor_scene.json") and not (OUT / f.name).exists():
        (OUT / f.name).symlink_to(f)
def one(f):
    fmt = "-bc4" if "_nir" in f.stem else ("-bc7" if MODE == "bc7" or "normal" in f.stem else "-bc1")
    out = OUT / "tex" / (f.stem + ".dds")
    if not out.exists():
        subprocess.run([str(NV / "nvcompress"), "-nocuda", "-silent", fmt, str(f), str(out)], check=True,
                       env=dict(os.environ, LD_LIBRARY_PATH=str(NV)), stdout=subprocess.DEVNULL)
with ThreadPoolExecutor(32) as ex:
    list(ex.map(one, sorted((SRC / "tex").glob("*.png"))))
s = (SRC / "falcor_scene.json").read_text().replace(".png", ".dds")
(OUT / "falcor_scene.json").write_text(s)
print("textures", sum(1 for _ in (OUT / "tex").glob("*.dds")), "->", OUT)
