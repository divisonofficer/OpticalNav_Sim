"""Indoor lighting scenarios: each light's role in its scene, named scenarios that set the roles' levels and the daylight,
and seeded random variations of them, for a VLN agent to meet a scene under many lightings.

A scene's lights come from its .blend (the converter's opticalnav-obj notes: label, object, material, shape, radiance) or
from robomituba's importer (groups fixture / fill / lamp). ``classify`` gives each a role:

- ``main``: the room's general light (ceiling panels, downlights, troffers, linear LEDs, coffers, "room light")
- ``task``: pendants, spots, track lights, sconces, floor, table and reading lamps
- ``decor``: string, festoon and micro lights, candles, embers, neon, cove and art washes, lanterns
- ``sign``: exit signs and pictograms (lit in an outage: they run on battery)
- ``display``: screens, menu boards, registers, chillers and vending machines (lit by themselves, off in an outage)
- ``daylight``: lights the scene's author put at windows to stand in for daylight (portals, window returns)
- ``fill``: the author's invisible rig lights (fill, bounce, key) and robomituba's softboxes

``SCENARIOS`` sets a level per role and the daylight (sky and sun); ``resolve`` turns a scenario and a seed into the
per-light factors (the render server's ``light_scale``), the environment's scale and the sun's level, and says what it
chose, so a frame can be reproduced and labelled.
"""
from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass, field

ROLES = ("main", "task", "decor", "sign", "display", "daylight", "fill")

# Keywords per role, matched on the light's label, object and material names (lower case), first role that matches wins:
# the order matters ("pendant glow" is a task light, "lamp glow" decor; "exit sign" a sign before anything else).
_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("sign", ("exit sign", "exit light", "pictogram", "emergency", "evacuat", "fire alarm")),
    ("display", ("screen", "monitor", "lcd", "menu display", "menu board", "register", "chiller", "fridge", "vending",
                 "television", "kiosk", "video", "pos screen")),
    ("daylight", ("daylight", "portal", "window return", "window light", "window fill", "sky", "sun ", "envwindowcard")),
    ("fill", ("softbox", " fill", "fill ", "bounce", " key ", "key ", "return", "rim light", "kicker")),
    ("decor", ("string", "festoon", "fairy", "micro", " fir ", "candle", "ember", "fire", "neon", "ribbon", "cove",
               "wash", "uplight", "lantern", "garland", "decor", "accent", "strip", "tablecandle", "tread", "step light",
               "floorline", "edison", "exposed bulb")),
    ("task", ("pendant", "globe", "dome", "chandelier", "track", "spot", "sconce", "reading", "desk", "task", "lamp",
              "practical", "bulb", "optic", "pool", "vanity", "stembase", "petal")),
    ("main", ("ceiling", "downlight", "recessed", "troffer", "linear", "batten", "fluorescent", "tube", "coffer",
              "luminaire", "panel", "room light", "fixture", "diffuser", "lens", "opal", "area")),
]


def _text(obj: dict, keys=("label", "object")) -> str:
    t = " ".join(str(obj.get(k) or "") for k in keys).lower().replace("_", " ")
    return " " + re.sub(r"[^a-z ]+", " ", t) + " "


def classify_one(obj: dict, group: str | None = None) -> str:
    """The role of one emitter from its note (``obj``) and its importer group ("fill" softboxes are fill lights)."""
    if group == "fill":
        return "fill"
    for t in (_text(obj), _text(obj, ("material",))):   # the names first; the material only when they say nothing
        for role, keys in _RULES:
            if any(k in t for k in keys):
                return role
    # no word to go by (HSSD hashes, "Area"): a ceiling panel of the author's rig counts as general light, a small
    # glowing part of a model as a task light
    return "main" if obj.get("emitter_shape") == "ceiling_panel" else "task"


def emitter_notes(text: str) -> dict[str, dict]:
    """Emitter id -> its opticalnav-obj note, from a scene file's text."""
    out = {}
    for note in re.findall(r"<!--opticalnav-obj:(\{.*?\})-->", text):
        try:
            obj = json.loads(note)
        except ValueError:
            continue
        if obj.get("is_emitter") and obj.get("id"):
            out[str(obj["id"])] = obj
    return out


def classify(notes: dict[str, dict], groups: dict[str, str] | None = None) -> dict[str, str]:
    """Light id -> role (ROLES) for every emitter note."""
    groups = groups or {}
    return {lid: classify_one(obj, groups.get(lid)) for lid, obj in notes.items()}


@dataclass(frozen=True)
class Scenario:
    """Levels per role (missing roles: 1), the daylight's level (sky and sun together, 1 = the scene's own) and how much the
    random variation may move them. ``emergency``: the share of main lights kept on as emergency lighting, at
    ``emergency_level``."""
    name: str
    levels: dict = field(default_factory=dict)
    daylight: float = 1.0
    emergency: float = 0.0
    emergency_level: float = 0.12
    note: str = ""
    sun: float | None = None   # the sun's own level (None: the daylight's): 0 with some daylight is dusk, sky light alone


SCENARIOS: dict[str, Scenario] = {s.name: s for s in (
    Scenario("normal", {}, 1.0, note="every light as the scene's author set it, daylight as the scene has it"),
    Scenario("day_lights_off", {"main": 0, "task": 0, "decor": 0, "fill": 0, "display": 1, "sign": 1}, 1.0,
             note="daytime, the room's lights switched off: only daylight through the windows"),
    Scenario("night", {}, 0.0, note="every room light on, no daylight"),
    Scenario("evening_ambient", {"main": 0, "task": 0.6, "decor": 1, "fill": 0.25}, 0.03,
             note="general lights off, pendants and decorative lights on, dusk outside"),
    Scenario("decor_only", {"main": 0, "task": 0, "decor": 1, "fill": 0, "display": 1}, 0.0,
             note="night, only the decorative lights (string lights, candles, washes) and screens"),
    Scenario("dim", {"main": 0.25, "task": 0.5, "decor": 1, "fill": 0.25}, 0.0,
             note="night, everything dimmed"),
    Scenario("after_hours", {"main": 0, "task": 0, "decor": 0.3, "fill": 0, "display": 1, "sign": 1}, 0.0,
             emergency=0.15, emergency_level=0.3, note="closed for the night: a few general lights dimmed, shelf lights low"),
    Scenario("dim_evening", {"main": 0, "task": 0.0003, "decor": 0.0015, "fill": 0, "display": 0, "sign": 1}, 0.01, sun=0.0,
             note="dusk after closing: the last sky light and lamps that only glow; a colour camera at its longest exposure and "
                  "highest gain still loses the furniture"),
    Scenario("outage_night", {"main": 0, "task": 0, "decor": 0, "fill": 0, "display": 0, "daylight": 0, "sign": 1},
             0.0, emergency=0.15, note="power cut at night: exit signs and a few emergency lights"),
    Scenario("outage_day", {"main": 0, "task": 0, "decor": 0, "fill": 0, "display": 0, "sign": 1}, 1.0,
             note="power cut in daytime: daylight and exit signs only"),
)}

# The random variation's draw: which scenarios, how often (a VLN episode should mostly see an ordinary room)
DEFAULT_MIX = {"normal": 0.30, "night": 0.15, "day_lights_off": 0.12, "evening_ambient": 0.12, "dim": 0.10,
               "decor_only": 0.07, "outage_night": 0.07, "outage_day": 0.07}


def _power(note: dict) -> float:
    """A light's power for comparisons: its mean radiance times the area of its two largest sides (m^2)."""
    rad = note.get("emitter_radiance") or 0.0
    rad = sum(rad) / len(rad) if isinstance(rad, (list, tuple)) and rad else float(rad or 0.0)
    size = sorted(float(v) for v in ((note.get("geometry") or {}).get("size_m") or [0.0, 0.0, 0.0]))[-2:]
    return rad * max(size[0] * size[1] if len(size) == 2 else 0.0, 1e-4)


def _fixture(lid: str) -> str:
    """The fixture a light belongs to: a panel's two sides ("<id>__back") are one light."""
    return lid[:-len("__back")] if lid.endswith("__back") else lid


def _emergency_pick(lids: list[str], notes: dict[str, dict], share: float) -> set[str]:
    """Which main lights stay on as emergency lights: ``share`` of the fixtures, spread over the floor plan (every k-th
    along a coarse order of their positions), at least one where there are any. Only the strongest fixtures that give
    80 % of the light: a small trim diffuser kept on lit nothing (GYEONGGI14_02's first outage frame was black). A
    fixture's both sides stay on together."""
    if not lids or share <= 0:
        return set()
    fixtures: dict[str, list[str]] = {}
    for lid in lids:
        fixtures.setdefault(_fixture(lid), []).append(lid)
    power = {f: sum(_power(notes.get(l) or {}) for l in ls) for f, ls in fixtures.items()}
    strong, total, run = [], sum(power.values()), 0.0
    for f in sorted(fixtures, key=lambda f: -power[f]):   # the strongest that give 80 % of the light
        if total > 0 and run >= 0.8 * total:
            break
        strong.append(f)
        run += power[f]

    def key(f):
        lid = fixtures[f][0]
        g = (notes.get(lid) or {}).get("geometry") or {}
        c = g.get("center") or [0.0, 0.0]
        return (round(float(c[0]) / 3.0), round(float(c[1]) / 3.0), f)
    order = sorted(strong, key=key)
    k = max(1, int(round(1.0 / share)))
    picked = order[::k] or order[:1]
    return {lid for f in picked for lid in fixtures[f]}


def resolve(scenario: str | dict | None, roles: dict[str, str], notes: dict[str, dict] | None = None,
            seed: int | None = None) -> dict:
    """A scenario for one scene: ``{"light_scale": {light id: factor}, "daylight": level, "scenario": name, "seed": seed,
    "jitter": ..., "off": [...], "emergency": [...]}``.

    ``scenario``: a name of SCENARIOS, "random" (drawn from DEFAULT_MIX by ``seed``), or a dict
    ``{"name": ..., "seed": ..., "jitter": 0..1, "failures": 0..1, "levels": {role: level}, "daylight": level,
    "sun": level}`` (the sun follows the daylight unless it or the scenario says otherwise).
    ``jitter`` multiplies each light by a factor drawn in [1 - jitter, 1 + jitter]; ``failures`` is each lit light's
    chance to be dead (a burnt-out bulb). With a seed both are reproducible; without one ("name" only) nothing is random.
    """
    notes = notes or {}
    spec = {"name": scenario} if isinstance(scenario, str) or scenario is None else dict(scenario)
    name = str(spec.get("name") or "normal")
    seed = spec.get("seed", seed)
    rng = random.Random(seed) if seed is not None else None
    if name == "random":
        if rng is None:
            raise ValueError("a random scenario needs a seed")
        names, weights = zip(*sorted(DEFAULT_MIX.items()))
        name = rng.choices(names, weights=weights)[0]
    if name not in SCENARIOS:
        raise ValueError(f"unknown lighting scenario {name!r} (have {sorted(SCENARIOS)}, random)")
    sc = SCENARIOS[name]
    levels = {r: float(sc.levels.get(r, 1.0)) for r in ROLES}
    levels.update({str(k): float(v) for k, v in dict(spec.get("levels") or {}).items() if k in ROLES})
    daylight = float(spec.get("daylight", sc.daylight))
    jitter = float(spec.get("jitter", 0.25 if rng is not None and "jitter" not in spec else 0.0))
    failures = float(spec.get("failures", 0.05 if rng is not None and "failures" not in spec else 0.0))
    if rng is None:
        jitter = failures = 0.0
    if not (0.0 <= jitter <= 1.0 and 0.0 <= failures <= 1.0 and daylight >= 0.0):
        raise ValueError("jitter and failures are 0..1, daylight >= 0")
    if rng is not None and daylight > 0 and "daylight" not in spec:
        daylight *= math.exp(rng.uniform(-0.7, 0.7))   # brighter or duller day (x 0.5 .. 2)
    sun = spec.get("sun", sc.sun)
    sun = daylight if sun is None else float(sun)
    if not sun >= 0.0:
        raise ValueError("sun >= 0")
    # emergency lights among the general lights; a scene without any (all pendants and spots) takes them from the task lights
    pool = [l for l, r in roles.items() if r == "main"] or [l for l, r in roles.items() if r == "task"]
    emergency = _emergency_pick(sorted(pool), notes, sc.emergency)
    scale, off = {}, []
    for lid in sorted(roles):
        role = roles[lid]
        f = levels[role] * (daylight if role == "daylight" else 1.0)
        if lid in emergency:
            f = sc.emergency_level
        if f > 0 and rng is not None:
            if rng.random() < failures and lid not in emergency and role != "sign":
                f = 0.0
                off.append(lid)
            else:
                f *= rng.uniform(1.0 - jitter, 1.0 + jitter)
        if abs(f - 1.0) > 1e-6:
            scale[lid] = round(f, 4 if f >= 0.01 else 7)   # (dim_evening's lamps are at 0.0003)
    return {"scenario": name, "seed": seed, "light_scale": scale, "daylight": round(daylight, 4), "sun": round(sun, 4), "jitter": jitter,
            "failures": failures, "off": off, "emergency": sorted(emergency), "levels": levels, "note": sc.note}


def summary(roles: dict[str, str]) -> dict[str, int]:
    """How many lights of each role a scene has."""
    out = {r: 0 for r in ROLES}
    for r in roles.values():
        out[r] += 1
    return out
