"""Albedo views at 8 headings from one position (find where the objects are). Usage: yaw_scan.py <scene dir> <out.png> gpu"""
import sys, os, math
import numpy as np
os.environ["OPTICALNAV_FALCOR_SCENE"] = sys.argv[1]
sys.path.insert(0, "/root/opticalnav_falcor/src/build/linux-gcc/bin/Release/python")
import falcor
from PIL import Image, ImageDraw
tb = falcor.Testbed(width=320, height=240, create_window=False, gpu=int(sys.argv[3]))
tb.load_scene("/root/opticalnav_falcor/opticalnav.pyscene"); tb.resize_frame_buffer(320, 240); tb.clock.pause()
g = tb.create_render_graph("A")
g.create_pass("VBuffer", "VBufferRT", {}); g.create_pass("PT", "PathTracer", {"samplesPerPixel": 1})
g.add_edge("VBuffer.vbuffer", "PT.vbuffer"); g.add_edge("VBuffer.viewW", "PT.viewW"); g.add_edge("VBuffer.mvec", "PT.mvec")
g.create_pass("Acc", "AccumulatePass", {"enabled": False}); g.add_edge("PT.color", "Acc.input"); g.mark_output("Acc.output"); g.mark_output("PT.albedo"); tb.render_graph = g
p = (20.76774, 2.16, 7.00297); d = (0.99647, 0.0, -0.08396); r = (0.08396, 0.0, 0.99647)
cam = tb.scene.camera; cam.up = falcor.float3(0, 1, 0); cam.focalLength = 0.5 * cam.frameHeight * 4 / 3 / math.tan(math.radians(30))
tiles = []
for deg in range(0, 360, 45):
    a = math.radians(deg); f = [math.cos(a) * d[i] + math.sin(a) * r[i] for i in range(3)]
    cam.position = falcor.float3(*p); cam.target = falcor.float3(*[p[i] + f[i] for i in range(3)])
    tb.frame(); tb.frame()
    im = Image.fromarray(g.get_output("PT.albedo").to_numpy().reshape(240, 320, 4)[..., :3])
    ImageDraw.Draw(im).text((6, 6), f"yaw +{deg} deg (right)", fill="yellow"); tiles.append(im)
out = Image.new("RGB", (1280, 480))
for i, t in enumerate(tiles): out.paste(t, ((i % 4) * 320, (i // 4) * 240))
out.save(sys.argv[2])
