"""A small test scene (a few thousand triangles) for Falcor vs Mitsuba checks when GPU memory is short.
Writes small/scene.xml + small/mesh/*.obj. The sky is r136's exported env.exr with r136's envmap rotation.
Usage: python make_small.py"""
import numpy as np
from pathlib import Path
D = Path(__file__).parent; (D / "mesh").mkdir(exist_ok=True)

def obj(name, v, f, uv=True):
    v = np.asarray(v, float); f = np.asarray(f, int)
    with open(D / "mesh" / f"{name}.obj", "w") as fh:
        for p in v: fh.write("v %f %f %f\n" % tuple(p))
        for a, b, c in f + 1: fh.write(f"f {a} {b} {c}\n")

def quad(name, o, u, w):  # o corner, u and w edges; normal = u x w
    o, u, w = map(np.array, (o, u, w)); obj(name, [o, o + u, o + u + w, o + w], [[0, 1, 2], [0, 2, 3]])

def box(name, lo, hi):
    x0, y0, z0 = lo; x1, y1, z1 = hi
    v = [[x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],[x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]]
    f = [[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[3,7,6],[3,6,2],[0,4,7],[0,7,3],[1,2,6],[1,6,5]]
    obj(name, v, f)

def sphere(name, c, r, n=48):
    th, ph = np.meshgrid(np.linspace(0, np.pi, n + 1), np.linspace(0, 2 * np.pi, 2 * n + 1), indexing="ij")
    v = np.stack([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)], -1).reshape(-1, 3) * r + c
    W = 2 * n + 1; f = []
    for i in range(n):
        for j in range(2 * n):
            a, b, c2, d = i * W + j, i * W + j + 1, (i + 1) * W + j + 1, (i + 1) * W + j
            f += [[a, c2, b], [a, d, c2]]
    obj(name, v, f)

# room 6 x 3 x 6 m, open toward +x (a glass pane there) and with a skylight gap in the ceiling
quad("floor", [-3, 0, -3], [0, 0, 6], [6, 0, 0])
quad("wall_back", [-3, 0, -3], [6, 0, 0], [0, 3, 0])
quad("wall_left", [-3, 0, 3], [0, 0, -6], [0, 3, 0])
quad("wall_front", [3, 0, 3], [-6, 0, 0], [0, 3, 0])
quad("ceiling", [-3, 3, -3], [4, 0, 0], [0, 0, 6])          # x in [-3, 1]: x in [1, 3] is open sky
quad("glass", [2.9, 0, 3], [0, 0, -6], [0, 3, 0])
box("table", [-1.5, 0.7, -1.5], [0.5, 0.75, -0.3])
box("table_leg", [-1.4, 0, -1.4], [-1.3, 0.7, -1.3])
box("cabinet", [-2.9, 0, 0.5], [-2.3, 1.2, 2.0])
sphere("metal", [-0.3, 1.05, -0.9], 0.3)
sphere("glassball", [1.2, 0.4, 0.8], 0.4)
quad("lamp", [-1.2, 2.95, -0.6], [0.6, 0, 0], [0, 0, 0.6])   # normal -y (faces down)

ENV = "/root/opticalnav_falcor/scenes/r136/env.exr"
S = lambda n, b, extra="": f'  <shape type="obj" id="{n}"><string name="filename" value="mesh/{n}.obj"/><boolean name="face_normals" value="{"false" if "sphere" in extra or n in ("metal", "glassball") else "true"}"/>{b}{extra}</shape>\n'
diffuse = lambda c: f'<bsdf type="twosided"><bsdf type="diffuse"><rgb name="reflectance" value="{c}"/></bsdf></bsdf>'
xml = f'''<scene version="3.0.0">
  <integrator type="path"><integer name="max_depth" value="10"/><integer name="rr_depth" value="100"/></integrator>
  <emitter type="envmap" id="environment"><string name="filename" value="{ENV}"/>
    <transform name="to_world"><matrix value="0 0 -1 0  0 1 0 0  1 0 0 0  0 0 0 1"/></transform></emitter>
  <emitter type="point" id="lamp_point"><point name="position" x="1.5" y="2.2" z="-2.0"/>
    <texture name="intensity" type="bandscale"><rgb name="nested" value="3.0 2.4 1.6"/></texture></emitter>
''' + S("floor", '<bsdf type="twosided"><bsdf type="pplastic"><rgb name="diffuse_reflectance" value="0.35 0.22 0.15"/><float name="alpha" value="0.15"/></bsdf></bsdf>') \
    + S("wall_back", diffuse("0.7 0.7 0.68")) + S("wall_left", diffuse("0.55 0.6 0.7")) + S("wall_front", diffuse("0.7 0.7 0.68")) \
    + S("ceiling", diffuse("0.8 0.8 0.8")) \
    + S("glass", '<bsdf type="dielectric"><float name="int_ior" value="1.5"/><rgb name="specular_transmittance" value="0.9 0.97 0.93"/></bsdf>') \
    + S("table", '<bsdf type="twosided"><bsdf type="pplastic"><rgb name="diffuse_reflectance" value="0.85 0.85 0.82"/><float name="alpha" value="0.05"/></bsdf></bsdf>') \
    + S("table_leg", diffuse("0.1 0.1 0.1")) + S("cabinet", diffuse("0.45 0.3 0.15")) \
    + S("metal", '<bsdf type="roughconductor"><string name="material" value="Au"/><float name="alpha" value="0.1"/></bsdf>') \
    + S("glassball", '<bsdf type="dielectric"><float name="int_ior" value="1.5"/></bsdf>') \
    + S("lamp", diffuse("0.8 0.8 0.8"), '<emitter type="area"><rgb name="radiance" value="12 11 9"/></emitter>') + "</scene>\n"
(D / "scene.xml").write_text(xml); print("wrote", D / "scene.xml")
