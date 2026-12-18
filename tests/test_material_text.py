"""The scene text's cheaper materials (server.flatten_blends_text, noise_octaves_text)."""
import os
import tempfile

from opticalnav_sim.server import flatten_blends_text, load_scene, noise_octaves_text

A = '<bsdf type="twosided"><bsdf type="diffuse" /></bsdf>'
B = '<bsdf type="twosided"><bsdf type="roughconductor" /></bsdf>'


def blend(x, y, w):
    return f'<bsdf type="blendbsdf"><float name="weight" value="{w}" />{x}{y}</bsdf>'


def test_flatten():
    nested = f'<shape id="s">{blend(blend(A, B, 0.2), A, 0.3)}</shape><bsdf type="diffuse" id="x" />'
    out = flatten_blends_text(nested)
    assert out.count("blendbsdf") == 1 and out.count('type="diffuse"') == 2 and 'value="0.13999999999999999"' in out
    assert out.startswith('<shape id="s">') and out.endswith('</shape><bsdf type="diffuse" id="x" />')
    other = blend(blend(A, B, 0.2), B, 0.3)   # not the same material twice: left alone
    assert flatten_blends_text(other) == other


def test_noise_octaves():
    text = '<string name="program" value="opos 1 0;noise %1 3 8 0.5 2 0 1 0;noise %2 2 2 0.5 2 0 1 0" />'
    assert noise_octaves_text(text, 4) == text.replace(" 3 8 ", " 3 4 ")
    assert noise_octaves_text(text, 0) == text


def test_panes_keep_their_ids():
    import mitsuba as mi
    if not hasattr(mi, "set_variant"):   # no Mitsuba on the path: the repository's mitsuba/ folder imports in its place
        import pytest
        pytest.skip("Mitsuba is not on the path")
    mi.set_variant("scalar_rgb" if "scalar_rgb" in mi.variants() else mi.variants()[0])
    mesh = mi.Mesh("t", 3, 1)
    p = mi.traverse(mesh)
    p["vertex_positions"], p["faces"] = [0, 0, 0, 1, 0, 0, 0, 1, 0], [0, 1, 2]
    p.update()
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "t.ply")
        mesh.write_ply(f)
        shape = ('<shape type="ply" id="shadowpass_{}"><string name="filename" value="' + f + '" />'
                 '<bsdf type="dielectric" /></shape>')
        text = f'<scene version="3.0.0">{shape.format("a")}{shape.format("b")}</scene>'
        assert sorted(s.id() for s in load_scene(mi, text).shapes()) == ["shadowpass_a", "shadowpass_b"]


if __name__ == "__main__":
    test_flatten()
    test_noise_octaves()
    test_panes_keep_their_ids()
    print("ok")
