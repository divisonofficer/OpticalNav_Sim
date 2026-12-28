"""A sensor's own light: the active illumination a camera or a ToF module carries (an 850 nm LED ring, a VCSEL array).

The render server lights a view's scene with a flash that rides the camera (variant ``active_polar``: the passive picture plus the
flash's; ``flash_band``: which band it lights; ``flash_offset``: where it sits, right, up, forward of the level view, metres;
``flash_scale``: a larger flash at the same power). Until now each sensor spelled those fields inline (hw.tof) or the viewer's
editor set them for the whole robot. An ``Emitter`` is a sensor's attribute that says them once: ``view_fields()`` is what its
views carry. It states the geometry and the band, not a power: the flash's strength is the server's (``flash_nir``/``flash_rgb``
of its look), the same for every emitter until a datasheet's optical power is wired in.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Emitter:
    """``band``: the light it gives, "nir", "rgb" or "both". ``offset_m``: its centre from where the server puts its flash, right,
    up, forward (the level view's axes), metres. That is on the sensor's axis, 0.2 m BEHIND the optical centre: a lamp d m ahead of
    the lens has forward d + 0.2. (0, 0, 0) stands for a ring around the lens.
    ``scale``: ``flash_scale`` (larger source, same power: fewer fireflies, softer shadows).
    ``beam``: the light falls off with the angle as the lab robot's 850 nm bar lamp's does (data/jai_lamp_beam.json), not evenly."""
    band: str = "nir"
    offset_m: tuple = (0.0, 0.0, 0.0)
    scale: float = 1.0
    beam: bool = False

    def __post_init__(self):
        if self.band not in ("rgb", "nir", "both"):
            raise ValueError(f"emitter band {self.band!r}: rgb, nir or both")
        if len(self.offset_m) not in (2, 3):
            raise ValueError("emitter offset_m is (right, up[, forward]) in metres")

    def view_fields(self) -> dict:
        """The view fields that switch this light on: the active variant, its band, and the offset and size when they are not
        the server's defaults (a view that leaves them out is the one it always was)."""
        # "active_polar" is the perturbed variant plus the flash: without "mirrors" it also shows the scene's random perturbation
        # mirrors (a tilted pane that is not in the scene). A light of one's own must not add them: show none.
        out = {"variant": "active_polar", "flash_band": self.band, "mirrors": {"density": 0.0, "glass": 0}}
        if any(self.offset_m):
            out["flash_offset"] = [float(v) for v in self.offset_m]
        if self.scale != 1.0:
            out["flash_scale"] = float(self.scale)
        if self.beam:
            out["flash_beam"] = True
        return out
