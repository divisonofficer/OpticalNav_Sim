import numpy as np
import pytest

from opticalnav_sim.server import locate_blocks


def test_blocks_found_in_merged_and_own_meshes():
    rng = np.random.default_rng(0)
    a, b, c = (rng.random((n, 3), dtype=np.float32) for n in (5, 7, 4))
    filler = rng.random((50, 3), dtype=np.float32)
    meshes = {
        "merged.vertex_positions": np.concatenate([filler, a, filler, b]),
        "lamp.vertex_positions": c,
    }
    out = locate_blocks(meshes, {"a": a, "b": b, "lamp": c})
    assert out == {"a": ("merged.vertex_positions", 50, 5),
                   "b": ("merged.vertex_positions", 105, 7),
                   "lamp": ("lamp.vertex_positions", 0, 4)}


def test_equal_shapes_merged_into_one_mesh_take_one_run_each():
    a = np.array([[1, 2, 3], [4, 5, 6]], np.float32)
    filler = np.array([[7, 7, 7]], np.float32)
    meshes = {"m.vertex_positions": np.concatenate([a, filler, a])}
    out = locate_blocks(meshes, {"x": a.copy(), "y": a.copy()})
    assert sorted(out.values()) == [("m.vertex_positions", 0, 2), ("m.vertex_positions", 3, 2)]


def test_negative_zero_matches_positive_zero():
    block = np.array([[-0.0, 1, 2], [3, 4, 5]], np.float32)
    meshes = {"m.vertex_positions": np.array([[9, 9, 9], [0.0, 1, 2], [3, 4, 5]], np.float32)}
    assert locate_blocks(meshes, {"s": block}) == {"s": ("m.vertex_positions", 1, 2)}


def test_shared_first_vertex_and_missing_block():
    a = np.array([[0, 0, 0], [1, 0, 0]], np.float32)
    b = np.array([[0, 0, 0], [0, 1, 0]], np.float32)
    meshes = {"m.vertex_positions": np.concatenate([a, b])}
    assert locate_blocks(meshes, {"a": a, "b": b}) == {"a": ("m.vertex_positions", 0, 2),
                                                       "b": ("m.vertex_positions", 2, 2)}
    with pytest.raises(RuntimeError):
        locate_blocks(meshes, {"x": np.array([[9, 9, 9]], np.float32)})
