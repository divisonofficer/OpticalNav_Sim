"""The render server's session record: the Model of the viewer (scene, variant, camera pose, settings).

The scene of the record is the scene the server holds: a viewer's ``open`` names it, and so does every scene the server
loads for any client (``note_loaded``), so a viewer follows the server and not the other way round.

The viewer (gui.py) is a ViewModel and the page a View: neither keeps the scene on its own. A scene is chosen by an
explicit command (POST /v1/session ``open``), and every viewer reads the record (GET /v1/session, long-polled on
``version``). ``open`` with a ``load`` (the view to load the scene with) is the one way a viewer has a scene loaded: the server does it
(server.make_handler), its renders are all "resident_only". The variant, pose and settings are the record's too: a viewer puts to use what
another set. ``/v1/render`` stays stateless for every
other client (MatterSim, batch scripts, a VLN agent), and none of them can edit the record (only the scene they load shows in it). Nothing is saved to disk: a
restarted server has no session, so no restart reloads a scene by itself.

Pose and settings are opaque to the server (the viewer defines them); it only checks they are JSON objects of a sane size.
"""
from __future__ import annotations

import json
import threading
import time

MAX_BYTES = 64 * 1024   # of one of ``pose`` or ``settings`` as JSON
COMMANDS = ("open", "set", "close")


class SessionError(ValueError):
    """A command the record refuses (the HTTP answer is 400)."""


def _object(name: str, value) -> dict:
    if not isinstance(value, dict):
        raise SessionError(f"{name} must be a JSON object")
    try:
        if len(json.dumps(value)) > MAX_BYTES:
            raise SessionError(f"{name} is over {MAX_BYTES} bytes")
    except (TypeError, ValueError) as exc:
        raise SessionError(f"{name} is not JSON: {exc}") from None
    return dict(value)


class SessionRecord:
    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._state: dict = {"version": 0, "scene": None, "variant": None, "pose": {}, "settings": {}, "client": None,
                             "changed_at": None, "load_error": None}

    def get(self, since: int | None = None, wait: float = 0.0) -> dict:
        """The record; with ``since``, once its version is newer (at most ``wait`` seconds), else as it is."""
        deadline = time.monotonic() + max(0.0, wait)
        with self._cv:
            while since is not None and self._state["version"] <= since:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self._cv.wait(left)
            return json.loads(json.dumps(self._state))

    def note_loaded(self, scene: str, variant: str | None = None) -> None:
        """The server loaded ``scene`` (any client's render or a robot's spawn): the scene it holds now is the session's scene,
        so every viewer follows it. The record keeps its pose and settings when it already names this scene; another
        scene starts with an empty pose (the viewer that opens it picks the viewpoint) and keeps the settings."""
        with self._cv:
            if self._state["scene"] == scene:
                return
            self._state = dict(self._state, scene=scene, variant=variant or self._state["variant"], pose={},
                               client="server", version=self._state["version"] + 1, changed_at=time.time())
            self._cv.notify_all()

    def note_load_error(self, scene: str, text: str) -> None:
        """The load ``open`` asked for failed: said to every viewer, while the record still names that scene."""
        with self._cv:
            if self._state["scene"] == scene:
                self._state = dict(self._state, load_error=str(text)[:400], version=self._state["version"] + 1)
                self._cv.notify_all()

    def apply(self, command: dict) -> dict:
        """One explicit command: ``open`` (scene, optional variant, pose, settings: a scene chosen by a user), ``set``
        (pose and settings merged, variant replaced: the camera moved, a setting changed) or ``close``. Answers the
        record; the version moves only when something changed."""
        if not isinstance(command, dict):
            raise SessionError("a command is a JSON object")
        cmd = command.get("cmd")
        if cmd not in COMMANDS:
            raise SessionError(f"cmd must be one of {list(COMMANDS)}")
        client = command.get("client")
        client = str(client)[:80] if client is not None else None
        with self._cv:
            new = dict(self._state, pose=dict(self._state["pose"]), settings=dict(self._state["settings"]))
            if cmd == "open":
                scene = command.get("scene")
                if not isinstance(scene, str) or not scene.strip():
                    raise SessionError("open needs a scene id")
                new.update(load_error=None, scene=scene, variant=command.get("variant"), pose=_object("pose", command.get("pose", {})))
                if "settings" in command:
                    new["settings"] = _object("settings", command["settings"])
            elif cmd == "set":
                if new["scene"] is None:
                    raise SessionError("no scene is open")
                if "scene" in command and command["scene"] != new["scene"]:
                    raise SessionError("set does not change the scene: open it (a scene is chosen on purpose)")
                if "pose" in command:
                    new["pose"].update(_object("pose", command["pose"]))
                if "settings" in command:
                    new["settings"].update(_object("settings", command["settings"]))
                if "variant" in command:
                    new["variant"] = command["variant"]
            else:  # close
                new.update(scene=None, variant=None, pose={}, settings={})
            if client is not None:
                new["client"] = client
            same = all(new[k] == self._state[k] for k in ("scene", "variant", "pose", "settings", "load_error"))
            if not same:
                new["version"] = self._state["version"] + 1
                new["changed_at"] = time.time()
                new["client"] = client if client is not None else self._state["client"]
                self._state = new
                self._cv.notify_all()
            return json.loads(json.dumps(self._state))
