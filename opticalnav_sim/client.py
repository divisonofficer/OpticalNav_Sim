"""HTTP client for the render server (stdlib only)."""
from __future__ import annotations

import http.client
import io
import json
import threading
import os
from urllib.parse import urlsplit

import numpy as np

DEFAULT_URL = "http://127.0.0.1:18770"



# body models registered per render server URL (register_body), to register them again after the server restarts
_BODIES: dict = {}
_BODIES_LOCK = threading.Lock()

class RenderClient:
    def __init__(self, url: str | None = None, timeout: float = 900.0, token: str | None = None):
        self.url = (url or os.environ.get("OPTICALNAV_SIM_URL") or DEFAULT_URL).rstrip("/")
        self.token = token or os.environ.get("OPTICALNAV_SIM_TOKEN")
        parts = urlsplit(self.url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"render server URL must be http(s)://host[:port], got {self.url!r}")
        self._host, self._port, self._https = parts.hostname, parts.port, parts.scheme == "https"
        self._prefix = parts.path.rstrip("/")
        self.timeout = timeout
        self._conn = None
        self.last_render_seconds = 0.0
        self.last_timing: dict[str, float] = {}

    def _connection(self):
        if self._conn is None:
            cls = http.client.HTTPSConnection if self._https else http.client.HTTPConnection
            self._conn = cls(self._host, self._port, timeout=self.timeout)
        return self._conn

    def _request(self, method: str, path: str, body: bytes | None = None,
                 content_type: str = "application/json") -> tuple[bytes, dict]:
        headers = {"Content-Type": content_type} if body is not None else {}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        for attempt in (0, 1):  # one reconnect for a keep-alive socket the server closed
            conn = self._connection()
            try:
                conn.request(method, self._prefix + path, body=body, headers=headers)
                resp = conn.getresponse()
                length = resp.getheader("Content-Length")
                if length is not None:  # read into a buffer of our own: arrays viewing it stay writable
                    data = bytearray(int(length))
                    view, got = memoryview(data), 0
                    while got < len(data):
                        n = resp.readinto(view[got:])
                        if not n:
                            raise ConnectionError("render server closed the connection mid-reply")
                        got += n
                else:
                    data = resp.read()
                break
            except (http.client.HTTPException, ConnectionError, OSError) as exc:
                conn.close()
                self._conn = None
                # a request that timed out is under way on the server: sent again, it ran twice (a .blend conversion of
                # 20 minutes started over beside the first one at the client's 15-minute timeout, and spoiled it)
                if attempt or isinstance(exc, TimeoutError):
                    raise
        if resp.status != 200:
            try:
                message = json.loads(data).get("error", data[:200])
            except ValueError:
                message = data[:200]
            raise RuntimeError(f"render server {resp.status} on {path}: {message}")
        return data, dict(resp.getheaders())

    def _json(self, path: str):
        return json.loads(self._request("GET", path)[0])

    def info(self) -> dict:
        return self._json("/v1/info")

    def status(self) -> dict:
        """What the render server is doing now (loading a scene, recording a freeze, rendering)."""
        return self._json("/v1/status")

    def pick(self, x: int, y: int) -> dict:
        """What the server's last Solid frame shows at pixel (x, y): shape, material, object (raster.RasterScene.pick)."""
        return self._json(f"/v1/pick?x={int(x)}&y={int(y)}")

    def lights(self, scan: str, point, radius: float = 1.5) -> list[dict]:
        """The lights of a loaded scene within ``radius`` m of ``point`` (scene frame), nearest first (GET /v1/lights)."""
        import urllib.parse
        q = urllib.parse.urlencode({"scan": scan, "x": point[0], "y": point[1], "z": point[2], "r": radius})
        return self._json(f"/v1/lights?{q}").get("lights", [])

    def scans(self) -> list[str]:
        return self._json("/v1/scans")

    def blends(self) -> list[dict]:
        """The .blend files the server offers (id, path, ready)."""
        return self._json("/v1/blends")

    def lighting(self, scan: str, scenario=None) -> dict:
        """A scene's lights by role and the lighting scenarios (``scenario`` None), or what ``scenario`` (a name, "random"
        or {"name", "seed", "jitter", "failures", "levels", "daylight"}) sets there: per-light factors, daylight, the
        choice made. A view takes the same ``"scenario"`` field and renders it."""
        body = {"scan": scan} if scenario is None else {"scan": scan, "scenario": scenario}
        return json.loads(self._request("POST", "/v1/lighting", json.dumps(body).encode())[0])

    def open_blend(self, id_or_path: str) -> dict:
        """Have the server convert (once) and serve a .blend: ``{"scan", "variants"}``. Takes seconds to minutes the first time."""
        key = "id" if not str(id_or_path).startswith("/") and "=" not in str(id_or_path) else "path"
        # a large scene converts, finds its movable objects and merges for over half an hour: a connection of its own
        # that waits that long (the shared one's timeout would end the wait and leave the server converting)
        slow = RenderClient(self.url, timeout=float(os.environ.get("OPTICALNAV_BLEND_TIMEOUT_S", "10800")), token=self.token)
        try:
            return json.loads(slow._request("POST", "/v1/blend", json.dumps({key: id_or_path}).encode())[0])
        finally:
            if slow._conn is not None:
                slow._conn.close()

    def refresh_physics(self, scan: str) -> dict:
        """Have the server find the scene's movable objects again (physics_tag: decisions set by hand changed) and merge
        its meshes again, dropping the loaded scene when that changed it: ``{"changed"}``. Seconds to a minute."""
        return json.loads(self._request("POST", "/v1/physics/refresh", json.dumps({"scan": scan}).encode())[0])

    def register_body(self, name: str, links: dict) -> dict:
        """Register a body model (robots, equipment: opticalnav_sim/bodies.py). A view then places it with
        ``"bodies": [{"id", "model": name, "links": {link: object-to-world 4x4}}]``."""
        def plain(v):
            return {k: (np.asarray(x).tolist() if k == "origin" else list(x) if isinstance(x, tuple) else x) for k, x in v.items()}
        payload = {"name": name, "links": {link: [plain(v) for v in visuals] for link, visuals in links.items()}}
        body = json.dumps(payload).encode()
        out = json.loads(self._request("POST", "/v1/bodies", body)[0])
        with _BODIES_LOCK:   # kept, to register again with a render server started since (_reregister_bodies)
            _BODIES.setdefault(self.url, {})[name] = body
        return out

    def _reregister_bodies(self) -> bool:
        """Every body model this process registered with this server, again: a server started anew knows none of them,
        and every view naming one failed ("unknown body model ... register it")."""
        with _BODIES_LOCK:
            bodies = list(_BODIES.get(self.url, {}).values())
        for body in bodies:
            self._request("POST", "/v1/bodies", body)
        return bool(bodies)

    def meta(self, scan: str) -> dict:
        return self._json(f"/v1/scans/{scan}/meta")

    def stats(self, scan: str) -> dict:
        """What the render server's resident scene for ``scan`` holds (shapes, BSDFs, lights, GPU memory)."""
        return self._json(f"/v1/scans/{scan}/stats")

    def connectivity(self, scan: str) -> list[dict]:
        return self._json(f"/v1/scans/{scan}/connectivity")

    def render(self, views: list[dict], stokes_dtype: str = "float16") -> list[dict[str, np.ndarray]]:
        """Render dataset-convention cameras. Each view: scan, variant, camera_to_world (4x4),
        width, height, hfov_deg, spp, seed, mode ("polar" | "rgb"), denoise. Returns per view
        {rgb, s0, s1, s2, s3} in polar mode or {rgb, radiance} in rgb mode."""
        def plain(v: dict) -> dict:
            out = dict(v, camera_to_world=np.asarray(v["camera_to_world"]).tolist())
            if v.get("bodies"):
                out["bodies"] = [dict(b, links={k: np.asarray(m).tolist() for k, m in b["links"].items()}) for b in v["bodies"]]
            return out

        payload = {"views": [plain(v) for v in views],
                   "stokes_dtype": stokes_dtype, "format": "raw"}
        body = json.dumps(payload).encode()
        try:
            data, headers = self._request("POST", "/v1/render", body)
        except RuntimeError as exc:   # a render server started since the bodies were registered: again, then once more
            if "unknown body model" not in str(exc) or not self._reregister_bodies():
                raise
            data, headers = self._request("POST", "/v1/render", body)
        self.last_render_seconds = float(headers.get("X-Render-Seconds", 0.0))
        self.last_timing = json.loads(headers.get("X-Render-Timing", "{}"))
        if headers.get("Content-Type") == "application/x-opticalnav-arrays":  # header + raw bytes: views, no copy
            size = int.from_bytes(data[:8], "little")
            arrays = {name: np.frombuffer(data, dtype=np.dtype(dt), count=int(np.prod(shape)) if shape else 1,
                                          offset=8 + size + off).reshape(shape)
                      for name, dt, shape, off, _ in json.loads(data[8:8 + size])}
        else:  # an older server: npz
            npz = np.load(io.BytesIO(data))
            arrays = {key: npz[key] for key in npz.files}
        out = [{} for _ in views]
        for key, value in arrays.items():
            name, _, index = key.rpartition("_")
            out[int(index)][name] = value
        return out

    def denoise(self, images: dict[str, np.ndarray], upscale: bool = False) -> dict[str, np.ndarray]:
        """OptiX-denoise finished images on the render server: ``s0``, ``s1``, ``s2`` (polar; S3 is left
        alone) or ``radiance``, each HxWx3, and/or the near-infrared ``nir_s0``, ``nir_s1``, ``nir_s2``
        (HxW), all in one call. Denoise an accumulated mean, not each pass before averaging. Sent and
        returned as float16; returned as float32. ``upscale``: ``radiance`` comes back at twice the width and
        height (OptiX's 2x upscaling model; a server on Mitsuba build b12 or later)."""
        buf = io.BytesIO()
        arrays = {k: np.asarray(v, dtype=np.float16) for k, v in images.items()}
        if upscale:
            arrays["upscale"] = np.ones(1, np.float16)
        np.savez(buf, **arrays)
        data, _ = self._request("POST", "/v1/denoise", buf.getvalue(), "application/octet-stream")
        npz = np.load(io.BytesIO(data))
        return {k: npz[k].astype(np.float32) for k in npz.files}

    def develop(self, camera: dict, radiance: np.ndarray, nir: np.ndarray) -> dict[str, np.ndarray]:
        """A finished render's light through a JAI Fusion on the server's GPU: ``camera`` as a view's "camera"; "rgb", "nir_camera", "meter"..."""
        buf = io.BytesIO()
        np.savez(buf, camera=np.array(json.dumps(camera)), radiance=np.asarray(radiance, np.float32), nir=np.asarray(nir, np.float32))
        data, _ = self._request("POST", "/v1/develop", buf.getvalue(), "application/octet-stream")
        npz = np.load(io.BytesIO(data))
        return {k: npz[k] for k in npz.files}

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
