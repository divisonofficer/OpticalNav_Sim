"""Shared by every test."""

import pytest


@pytest.fixture(autouse=True)
def _own_robot_prefs(tmp_path_factory, monkeypatch):
    """A test's robot remembers in a file of its own: RobotHost's session writes the chosen rig to the user's
    ~/.cache/opticalnav_sim/viewer_robot.json otherwise, and the render server came back with a test's rig."""
    from opticalnav_sim import robot_view

    monkeypatch.setattr(robot_view.RobotSession, "PREFS", tmp_path_factory.mktemp("prefs") / "viewer_robot.json")
