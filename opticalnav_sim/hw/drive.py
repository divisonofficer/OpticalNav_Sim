"""Mobile bases: what moves a robot. ``Drive`` is the contract a base fulfils towards the world and the viewer;
``WheeledDrive`` is every base on rolling wheels (kinematic, or a planar rigid body on its tyres' friction), and a drive
type says only where its wheels are and how a motion becomes wheel angles and speeds:

    FourWheelSteering    every wheel steers and drives (Ackermann, oblique, sideways, spin): the Ranger Mini
    DifferentialDrive    two driven wheels on one axle and casters: the TurtleBot 4

A new drive type implements ``wheel_xy`` and ``wheel_targets`` (and, where they differ, ``capabilities``, ``intent``,
``limit``, ``link_frames``, ``visuals``). A base that does not roll (legs, tracks) subclasses ``Drive`` itself.

A wheeled base is ideal unless it is given an ``imperfection`` (``Imperfection``, or a preset's name of IMPERFECTIONS):
what a real one measured does that the commands do not say (one side's wheels turning more, a distance and a turn
gain, a reported turn rate that is not the true one).
"""
from __future__ import annotations

import difflib
import functools
import math
import zlib
from dataclasses import dataclass, field, fields, replace

import numpy as np

from .actor import Spec
from .transform import Transform, rpy_matrix


@dataclass
class Twist:
    """Body velocity in the base frame: forward and left (m/s), turn rate (rad/s, counter-clockwise)."""
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0


@dataclass(frozen=True)
class Imperfection:
    """What a real wheeled base does that its commands do not say, as measured on one (opt-in: a drive without one is
    ideal). Applied where the drive turns a command into wheel speeds:

    * **Right/left asymmetry** while driving: with ``r`` the right wheels' travel over the left ones', the left wheels
      turn ``g * 2 / (1 + r)`` and the right ones ``g * 2 r / (1 + r)`` times what the command asks (the mean travel
      is ``g`` times the command's). The steering angles stay as commanded (the steering encoders read what was asked
      while the path curves), and the body turns as a differential drive's would, (right travel - left travel) /
      track: the tyres skid sideways under the difference. (The drive's rolling model would turn it less: for r = 1.05
      over 250 mm on the Ranger, the least squares over four wheels at 0 degrees 0.68 degrees, b^2 / (a^2 + b^2) of
      it, and its tyres with one friction circle 0.42, against the 1.92 the travel difference gives and the real robot
      showed.) ``asymmetry``: ``constant`` (``r`` = ``ratio_mean`` + an independent draw of
      deviation ``ratio_sd`` per step) or ``floor_field`` (``r`` = ``ratio_mean`` + a smooth random field over the
      floor, the same in either direction and seeded by the scene, + the per-step draw; ``field_sd`` its deviation,
      ``field_length_m`` its correlation length: covariance ``field_sd^2 exp(-d^2 / 2 field_length_m^2)``).
    * **Distance gain** ``g``: ``distance_gain`` + a draw of deviation ``distance_sd`` per step.
    * **Turn gain** ``turn_gain`` of a turn in place (a command with no travel): the true turn over the commanded one,
      no asymmetry.
    * **Reported turn rate**: the robot's own angular velocity is ``reported_turn_gain`` times the true one
      (``state.reported_wz``, integrated in ``state.reported_yaw``).

    A step is a motion from rest to rest; a new draw is taken at each start from rest and every ``step_m`` of
    commanded travel while it goes on. The draws are a function of (``seed``, the actor's name, the draw's number):
    the same drive gives the same draws, and a state put back (snapshot, restore) draws again what it drew."""
    asymmetry: str = "constant"         # constant | floor_field
    ratio_mean: float = 1.0             # right over left wheel travel
    ratio_sd: float = 0.0               # its independent deviation per step
    field_sd: float = 0.0               # floor_field: the field's deviation
    field_length_m: float = 0.3         # floor_field: its correlation length
    distance_gain: float = 1.0          # travel over the commanded travel
    distance_sd: float = 0.0            # its deviation per step
    turn_gain: float = 1.0              # a turn in place over the commanded turn
    reported_turn_gain: float = 1.0     # the robot's reported angular velocity over the true one
    step_m: float = 0.25                # commanded travel between draws while driving on
    seed: int = 0
    note: str = ""

    ASYMMETRIES = ("constant", "floor_field")
    FEATURES = 64                       # cosines of the floor field

    def __post_init__(self):
        if self.asymmetry not in self.ASYMMETRIES:
            raise ValueError(f"imperfection.asymmetry is {' or '.join(self.ASYMMETRIES)}, not {self.asymmetry!r}")
        if not self.ratio_mean > 0.0 or not self.step_m > 0.0 or not self.field_length_m > 0.0:
            raise ValueError("imperfection: ratio_mean, step_m and field_length_m are > 0")

    def field(self, scene_seed: int, x: float, y: float) -> float:
        """The floor field's value at a world point (0 for ``constant``): random Fourier features (Rahimi and Recht
        2007), ``FEATURES`` cosines whose frequencies are drawn from the covariance's spectrum, so the same scene's
        floor has the same field wherever and whenever it is driven over. Nothing is stored."""
        if self.asymmetry != "floor_field" or self.field_sd <= 0.0:
            return 0.0
        k, phase = _field_features(int(self.seed), int(scene_seed), self.FEATURES, float(self.field_length_m))
        return float(self.field_sd * math.sqrt(2.0 / self.FEATURES) * np.cos(k @ np.array([x, y]) + phase).sum())


@functools.lru_cache(maxsize=64)
def _field_features(seed: int, scene_seed: int, n: int, length: float) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng([seed, scene_seed, 0x6670])
    return rng.normal(0.0, 1.0 / length, (n, 2)), rng.uniform(0.0, 2.0 * math.pi, n)


# Measured on the real AgileX Ranger Mini 2.0 by the VLN team, 2026-12-14/15: dual Ackermann, steering command 0, flat
# indoor floor, battery ~50 %, wheel odometers, a camera check on 8 forward steps. 58 uncorrected 250 mm steps
# (tests/data/ranger_mini_steps_2026_12.csv, forward and backward at 0.025 to 0.1 m/s): right over left travel 1.0525 on
# average, deviation 0.0325 a step, no dependence on speed (1.051 forward, 1.056 backward); travel 252.8 mm, deviation
# 2.9 mm. Spins: 15 degrees commanded turned 15.8 by the camera, while the robot's reported angular velocity integrated
# to 14.5 to 14.9 (14.7). Over 11 five-step blocks on one 1.25 m strip the ratio follows the place on the floor (by 0.25 m
# from the start, forward 1.047 1.086 1.082 1.033 1.010, backward over the same ground 1.036 1.076 1.086 1.063 1.019),
# with a deviation of 0.016 to 0.030 a step at one place: ``floor_field`` is that hypothesis (one strip in one room;
# a slope and a friction pattern cannot be told apart), its field fitted by maximum likelihood to those ten position
# means (each the field averaged over its 0.25 m plus noise of 0.02 / sqrt(blocks)): field_sd 0.033, field_length_m
# 0.31 (weakly determined: five places), the mean the strip's 1.053 (the fit's own, 1.040, rests on five correlated
# places). The lag-1 autocorrelation of the 58 steps (0.22) is that place effect, not a process in time.
_RANGER = dict(distance_gain=1.011, distance_sd=0.0115, turn_gain=15.8 / 15.0, reported_turn_gain=14.7 / 15.8, step_m=0.25)
IMPERFECTIONS = {
    "ranger_mini_2026_12": Imperfection(asymmetry="constant", ratio_mean=1.0525, ratio_sd=0.0325, **_RANGER,
                                        note="AgileX Ranger Mini 2.0, VLN team 2026-12-14/15: constant asymmetry"),
    "ranger_mini_2026_12_floor": Imperfection(asymmetry="floor_field", ratio_mean=1.053, ratio_sd=0.02, field_sd=0.033,
                                              field_length_m=0.31, **_RANGER,
                                              note="AgileX Ranger Mini 2.0, VLN team 2026-12-14/15: asymmetry by the place "
                                                   "on the floor (a hypothesis from one 1.25 m strip)"),
}


def imperfection_of(value) -> Imperfection | None:
    """An imperfection from what a file or a caller gives: None, an ``Imperfection``, a preset's name, or a mapping of
    its numbers (``preset``: a preset to start from)."""
    if value is None or isinstance(value, Imperfection):
        return value
    if isinstance(value, str):
        if value not in IMPERFECTIONS:
            near = difflib.get_close_matches(value, list(IMPERFECTIONS), 1)
            raise ValueError(f"no imperfection preset {value!r}" + (f" (did you mean {near[0]!r}?)" if near else f" (have: {', '.join(sorted(IMPERFECTIONS))})"))
        return IMPERFECTIONS[value]
    if isinstance(value, dict):
        keys = ["preset", *(f.name for f in fields(Imperfection))]
        for k in value:
            if k not in keys:
                near = difflib.get_close_matches(str(k), keys, 1)
                raise ValueError(f"imperfection: unknown key {k!r}" + (f" (did you mean {near[0]!r}?)" if near else f" (has: {', '.join(sorted(keys))})"))
        start = imperfection_of(value["preset"]) if value.get("preset") is not None else Imperfection()
        return replace(start, **{k: v for k, v in value.items() if k != "preset"})
    raise ValueError(f"an imperfection is a preset's name or a mapping of its numbers, not {value!r}")


@dataclass
class DriveState:
    """What every drive's state has (the world, the viewer and recordings read it)."""
    command: Twist = field(default_factory=Twist)
    twist: Twist = field(default_factory=Twist)        # the body's velocity now (base frame)
    odometry: np.ndarray = field(default_factory=lambda: np.zeros(3))   # x, y, yaw the base itself counts, from where it started
    ground: object = None                              # hw.ground.Ground, set when it enters a world
    collided: bool = False                             # the last step was stopped by an obstacle
    contact: np.ndarray = None                         # the floor's height under each contact point (with a height map)
    dt: float = 0.05                                   # the last step's length (the suspension's: hw.suspension)
    body: object = None                                # hw.suspension.BodyState: the body on its springs


@dataclass
class WheeledState(DriveState):
    steer: np.ndarray = None                           # rad per wheel (0 for a wheel that does not steer)
    speed: np.ndarray = None                           # m/s at each wheel's rim, along its heading
    roll: np.ndarray = None                            # rad each wheel has turned
    setpoint: np.ndarray = None                        # the drives' speed setpoints, m/s (dynamics)
    slip: np.ndarray = None                            # m/s each tyre slides over the ground (dynamics)
    mu: np.ndarray = None                              # friction coefficient under each wheel (dynamics)
    trace: np.ndarray = None                           # the last dynamic step's (time, x, y, yaw) after each substep (dynamics)
    # what the robot reports of itself (WheeledDrive.encoder_report): its angular velocity, and the steps it made
    reported_wz: float = 0.0                           # rad/s: the robot's own angular velocity (Imperfection.reported_turn_gain)
    reported_yaw: float = 0.0                          # rad: that, integrated
    moving: bool = False                               # a step is under way (it started from rest)
    steps: int = 0                                     # steps made from rest to rest
    step_mark: np.ndarray = None                       # m each wheel had travelled when the step under way started
    last_step: np.ndarray = None                       # m each wheel travelled in the last step made
    # an imperfection's (Imperfection): plain numbers only, so that a copy of the state's fields puts it back
    seed: int = 0                                      # its actor's (hw.actor.World.spawn)
    scene_seed: int = 0                                # its scene's (enter): the floor field
    draws: int = 0                                     # draws taken
    ratio_draw: float = 0.0                            # the step's own deviation of the right/left ratio
    gain_draw: float = 1.0                             # the step's distance gain
    since_draw: float = 0.0                            # m of commanded travel since the last draw
    spinning: bool = False                             # the last command was a turn in place
    side: np.ndarray = None                            # each wheel's share of the asymmetry, the last step
    skid: np.ndarray = None                            # the body's twist from the asymmetry, the last step (vx, vy, wz)


@dataclass
class Drive(Spec):
    """A base that moves over the ground. Subclasses give ``contacts``, ``footprint``, ``apply`` and ``step``; the rest
    has defaults."""
    kind = "robot"

    # --- what a drive type must give --------------------------------------------------------------------------------
    def contacts(self) -> np.ndarray:
        """Where it touches the floor (N x 2, base frame): its height, roll and pitch follow the floor under these."""
        raise NotImplementedError

    def footprint(self) -> np.ndarray:
        """Its outline on the floor (N x 2, a convex polygon in order, base frame)."""
        raise NotImplementedError

    def apply(self, state, control) -> None:
        """Set the command: a ``Twist``, or a control of the drive's own."""
        raise NotImplementedError

    # --- what it may say about itself --------------------------------------------------------------------------------
    def capabilities(self) -> dict:
        """For a driver's controls: which of them mean something. ``steer_deg``: the largest steering angle, or None."""
        return {"type": type(self).__name__, "max_speed": None, "max_spin": None, "lateral": False, "steer_deg": None}

    def intent(self, forward: float = 0.0, turn: float = 0.0, side: float = 0.0, speed: float = 0.5, steer_deg: float = 20.0):
        """What a driver's keys ask for (each -1, 0 or 1; forward, left, left) as a control of this drive."""
        return Twist(forward * speed, 0.0, turn * 1.0)

    def control(self, body: dict):
        """A control from a message: ``{"mode": "twist", vx, vy, wz}`` or ``{"mode": "drive", forward, turn, side,
        speed, steer_deg}``. A drive type adds its own modes."""
        num = lambda k, d=0.0: float(body.get(k, d))  # noqa: E731
        mode = str(body.get("mode", "twist"))
        if mode == "twist":
            return Twist(num("vx"), num("vy"), num("wz"))
        if mode == "drive":
            return self.intent(num("forward"), num("turn"), num("side"), num("speed", 0.5), num("steer_deg", 20.0))
        raise ValueError(f"{type(self).__name__} has no control mode {mode!r}")

    def wheel_report(self, state) -> list[dict]:
        """Per wheel, what a display shows: name, label, steer_deg (None: does not steer), speed, slip, mu."""
        return []

    def encoder_report(self, state) -> dict:
        """What its own encoders say (WheeledDrive's: each wheel's travel, steering, rpm, the reported turn, the last
        step). Empty: nothing."""
        return {}

    def stop(self, state, keep: str = "") -> None:
        """An obstacle took the motion: all of it, or what is not in ``keep`` ("turn", "travel")."""
        t = state.twist
        state.twist = Twist(0.0, 0.0, t.wz) if keep == "turn" else Twist(t.vx, t.vy, 0.0) if keep == "travel" else Twist()

    def posture(self, state) -> np.ndarray:
        """Numbers that change when a link moves against the base (degrees): a display redraws when they do."""
        return np.zeros(0)

    def mounts(self) -> dict:
        """Named places equipment goes on: name -> (link, Transform). ``deck``: the top of the robot."""
        first = next(iter(self.link_frames(None)))
        return {"deck": (first, Transform())}

    # --- with the world ----------------------------------------------------------------------------------------------
    def enter(self, state, world) -> None:
        state.ground = world.ground

    def settle(self, state, old: Transform, pose: Transform, ground, _partial: bool = False):
        """The pose after a step, as the ground allows it: stopped where the footprint would cover something higher than
        a step (what is free of the step is still taken: the turn, the travel, or the slide along a wall), else set on
        the floor under the contact points: their heights give the base's height, roll and pitch."""
        if ground.heights is None:
            state.collided = False
            return pose
        step = getattr(self, "step_m", None)
        if step is not None and step > ground.step:   # this robot climbs more than the ground's default (step_m)
            import copy
            ground = copy.copy(ground)
            ground.step = float(step)
        yaw = math.radians(pose.rpy_deg[2])
        c, s = math.cos(yaw), math.sin(yaw)
        points = np.asarray(self.contacts(), dtype=np.float64)
        # each contact's height: the floor under it, unless that is more than a step from where it stood (a kerb, a
        # wall, a drop: it does not take that, and the footprint test below stops the robot)
        last = state.contact
        z = np.array([ground.height(pose.xyz[0] + c * px - s * py, pose.xyz[1] + s * px + c * py,
                                    near=None if last is None else float(last[i])) for i, (px, py) in enumerate(points)])
        # the plane through the contact points, in the base's own axes: z = a x + b y + z0
        a, b, z0 = (float(v) for v in np.linalg.lstsq(np.c_[points, np.ones(len(points))], z, rcond=None)[0])
        foot = np.asarray(self.footprint(), dtype=np.float64)
        corners = (np.c_[foot, np.zeros(len(foot)), np.ones(len(foot))] @ pose.matrix().T)[:, :2]
        if ground.blocked(corners, z0, (a * c - b * s, a * s + b * c), pose.xyz[:2]):
            if _partial:
                return None
            moved = math.hypot(pose.xyz[0] - old.xyz[0], pose.xyz[1] - old.xyz[1]) > 1e-9
            turned = abs(pose.rpy_deg[2] - old.rpy_deg[2]) > 1e-9
            parts = []
            if moved and turned:
                parts = [("turn", Transform((old.xyz[0], old.xyz[1], pose.xyz[2]), pose.rpy_deg)),
                         ("travel", Transform(pose.xyz, (pose.rpy_deg[0], pose.rpy_deg[1], old.rpy_deg[2])))]
            if moved:  # along a wall: the step's part along world x, or along world y
                parts += [("slide", Transform((pose.xyz[0], old.xyz[1], pose.xyz[2]), pose.rpy_deg)),
                          ("slide", Transform((old.xyz[0], pose.xyz[1], pose.xyz[2]), pose.rpy_deg))]
            for kind, part in parts:
                if math.hypot(part.xyz[0] - old.xyz[0], part.xyz[1] - old.xyz[1]) < 1e-9 and \
                        abs(part.rpy_deg[2] - old.rpy_deg[2]) < 1e-9:
                    continue
                done = self.settle(state, old, part, ground, _partial=True)
                if done is not None:
                    state.collided = True   # it touched, and gave way
                    if kind != "slide":
                        self.stop(state, keep=kind)
                    return done
            state.collided = True
            self.stop(state)
            return old
        state.collided, state.contact = False, z
        hz = float(getattr(self, "suspension_hz", 0.0) or 0.0)
        if hz > 0.0 and hasattr(self, "wheel_xy"):
            # on springs (hw.suspension): each wheel's ground where its rim meets it, the body bounced toward them
            from . import suspension
            wheels = np.asarray(self.wheel_xy(), dtype=np.float64)
            world = np.c_[pose.xyz[0] + c * wheels[:, 0] - s * wheels[:, 1], pose.xyz[1] + s * wheels[:, 0] + c * wheels[:, 1]]
            g = suspension.rim_heights(ground, world, yaw, float(getattr(self, "wheel_radius", 0.1)), near=z[:len(wheels)])
            body = state.body
            if body is None:   # it starts at rest on the plane through them
                ga, gb, gz = (float(v) for v in np.linalg.lstsq(np.c_[wheels, np.ones(len(wheels))], g, rcond=None)[0])
                body = suspension.BodyState(gz, ga, gb, ground=g.copy())
            share = self.load_share()[:len(wheels)] if hasattr(self, "load_share") else np.full(len(wheels), 1.0 / len(wheels))
            share = share / max(float(share.sum()), 1e-9)
            size = getattr(self, "size", (0.6, 0.5, 0.3))
            mass = float(getattr(self, "mass", 20.0))
            inertia = (mass * (size[1] ** 2 + size[2] ** 2) / 12.0 * 1.5, mass * (size[0] ** 2 + size[2] ** 2) / 12.0 * 1.5)
            body = suspension.advance(body, g, wheels, share, mass, inertia, hz, float(getattr(self, "suspension_zeta", 0.2)),
                                      float(state.dt))
            state.body = body
            return Transform((pose.xyz[0], pose.xyz[1], body.z), (math.degrees(math.atan(body.b)), -math.degrees(math.atan(body.a)),
                                                                pose.rpy_deg[2]))
        return Transform((pose.xyz[0], pose.xyz[1], z0), (math.degrees(math.atan(b)), -math.degrees(math.atan(a)), pose.rpy_deg[2]))


@dataclass
class WheeledDrive(Drive):
    """A base on rolling wheels, some or all of them steered. ``dynamics`` off: they never slip. On: a planar rigid body
    on its tyres (``_step_dynamic``). Casters carry load and do nothing else."""
    wheel_radius: float = 0.1
    wheel_width: float = 0.05
    size: tuple = (0.6, 0.5, 0.3)       # length, width, height of the body, m
    clearance: float = 0.05
    step_m: float | None = None         # the highest rise its wheels take (a kerb, a mat); None: the ground's (Ground.step)
    kerb_mass: float = 20.0             # kg
    payload: float = 0.0                # kg carried (hw.config adds what is mounted)
    max_payload: float | None = None    # kg, the maker's limit
    com_xy: tuple = (0.0, 0.0)          # where the mass is, base frame: the wheels' share of the load
    max_speed: float = 1.0              # m/s
    max_spin: float = 2.0               # rad/s
    max_accel: float = 1.0              # m/s^2: the drives' speed ramp
    max_steer_rate_deg: float = 180.0
    steer_tolerance_deg: float = 15.0   # wheels further than this from their angle are turned before the base drives
    link_visuals: dict | None = None    # link -> [Visual], given instead of the placeholder (a URDF's, a structure file's)
    # --- dynamics ---
    dynamics: bool = False
    motor_torque: float = 10.0          # N m at a wheel
    wheel_inertia: float = 0.01         # kg m^2
    yaw_inertia: float | None = None    # kg m^2 about the vertical axis; None: a uniform box of the robot's size
    slip_speed: float = 0.03            # m/s: below it a tyre's force rises with slip, above it is the friction limit
    drive_gain: float = 40.0            # N m per rad/s of wheel speed error (the drives' speed loop)
    substep: float = 5.0e-4             # s
    # --- suspension (hw.suspension): 0 Hz is none, the body set on the plane through its contacts ---
    suspension_hz: float = 0.0          # the body's bounce frequency on its springs
    suspension_zeta: float = 0.2        # their damping ratio
    # --- a real one's imperfection (Imperfection, a preset's name of IMPERFECTIONS, or a mapping): None, ideal ---
    imperfection: object = None

    def __post_init__(self):
        self.imperfection = imperfection_of(self.imperfection)

    # --- the wheels --------------------------------------------------------------------------------------------------
    def wheel_xy(self) -> np.ndarray:
        """The driven wheels' contact points (N x 2, base frame)."""
        raise NotImplementedError

    def wheel_targets(self, twist: Twist, steer_now: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Steering angle and signed speed of each wheel for a body twist."""
        raise NotImplementedError

    def wheel_names(self) -> list[tuple[str, str]]:
        """(link suffix, label) of each wheel."""
        return [(str(i), f"바퀴 {i + 1}") for i in range(len(self.wheel_xy()))]

    def caster_xy(self) -> np.ndarray:
        return np.zeros((0, 2))

    def steers(self) -> bool:
        return False

    def limit(self, t: Twist) -> Twist:
        """A twist as the base can do it: no wheel over the top speed (the direction kept), no faster spin than it has."""
        xy = self.wheel_xy()
        fastest = float(np.max(np.hypot(t.vx - t.wz * xy[:, 1], t.vy + t.wz * xy[:, 0])))
        k = min(1.0, self.max_speed / fastest) if fastest > 0.0 else 1.0
        return Twist(t.vx * k, t.vy * k, t.wz * k)

    # --- Drive ---------------------------------------------------------------------------------------------------------
    @property
    def mass(self) -> float:
        return self.kerb_mass + self.payload

    def contacts(self) -> np.ndarray:
        return np.vstack([self.wheel_xy(), self.caster_xy()])

    def footprint(self) -> np.ndarray:
        a, b = self.size[0] / 2.0, self.size[1] / 2.0
        return np.array([[-a, -b], [a, -b], [a, b], [-a, b]])

    def load_share(self) -> np.ndarray:
        """The share of the weight on each contact point (static, level ground): forces and moments about ``com_xy``
        in balance, as even as that allows. A contact that would have to pull carries nothing."""
        p = self.contacts() - np.asarray(self.com_xy)
        share = np.maximum(np.linalg.pinv(np.vstack([np.ones(len(p)), p.T])) @ np.array([1.0, 0.0, 0.0]), 0.0)
        return share / share.sum()

    def make_state(self) -> WheeledState:
        n = len(self.wheel_xy())
        return WheeledState(steer=np.zeros(n), speed=np.zeros(n), roll=np.zeros(n), setpoint=np.zeros(n), slip=np.zeros(n),
                            step_mark=np.zeros(n))

    def enter(self, state, world) -> None:
        super().enter(state, world)
        if isinstance(state, WheeledState):   # the floor field of an imperfection is the scene's
            state.scene_seed = zlib.crc32(str(getattr(world, "scene", "") or "").encode())

    def to_twist(self, control) -> Twist:
        return control

    def apply(self, state, control) -> None:
        state.command = self.limit(self.to_twist(control))

    def capabilities(self) -> dict:
        return {"type": type(self).__name__, "max_speed": self.max_speed, "max_spin": self.max_spin, "lateral": False, "steer_deg": None}

    def intent(self, forward=0.0, turn=0.0, side=0.0, speed=0.5, steer_deg=20.0):
        return Twist(forward * min(speed, self.max_speed), 0.0, turn * min(1.0, self.max_spin))

    def wheel_report(self, state) -> list[dict]:
        zeros = np.zeros(len(self.wheel_xy()))
        mu, slip = (zeros if v is None else v for v in (state.mu, state.slip))
        return [{"name": n, "label": label, "steer_deg": round(math.degrees(float(state.steer[i])), 1) if self.steers() else None,
                 "speed": round(float(state.speed[i]), 3), "slip": round(float(slip[i]), 3), "mu": round(float(mu[i]), 3)}
                for i, (n, label) in enumerate(self.wheel_names())]

    def stop(self, state, keep: str = "") -> None:
        super().stop(state, keep)
        state.skid = None   # the twist is not the one the asymmetry was laid over
        if not keep:
            state.speed, state.setpoint = np.zeros_like(state.speed), np.zeros_like(state.speed)

    def posture(self, state) -> np.ndarray:
        return np.degrees(state.steer)

    def mounts(self) -> dict:
        return {"deck": ("top_plate", Transform())}

    def body_twist(self, steer: np.ndarray, speed: np.ndarray) -> Twist:
        """The body twist the wheels make without slipping (least squares over the wheels: exact when they agree)."""
        xy = self.wheel_xy()
        n = len(xy)
        a, b = np.zeros((2 * n, 3)), np.zeros(2 * n)
        for i in range(n):
            a[2 * i] = (1.0, 0.0, -xy[i, 1])
            a[2 * i + 1] = (0.0, 1.0, xy[i, 0])
            b[2 * i], b[2 * i + 1] = speed[i] * math.cos(steer[i]), speed[i] * math.sin(steer[i])
        vx, vy, wz = np.linalg.lstsq(a, b, rcond=None)[0]
        return Twist(float(vx), float(vy), float(wz))

    def step(self, state: WheeledState, pose: Transform, dt: float) -> Transform:
        state.dt = float(dt)
        want_steer, want_speed = self.wheel_targets(state.command, state.steer)
        turn = math.radians(self.max_steer_rate_deg) * dt
        state.steer = state.steer + np.clip(want_steer - state.steer, -turn, turn)
        # Wheels far from their angle (a change of mode: forward to sideways) are turned with the base at rest, as the
        # robot does; within ``steer_tolerance_deg`` they drive on, a little slower, while they finish turning.
        off = float(np.max(np.abs(want_steer - state.steer)))
        want_speed = want_speed * (math.cos(off) if off <= math.radians(self.steer_tolerance_deg) else 0.0)
        imp = self.imperfection
        new = self._roll(state, pose, dt, want_speed) if imp is None else self._step_imperfect(state, pose, dt, want_speed, imp)
        self._report(state, dt, 1.0 if imp is None else imp.reported_turn_gain)
        return new

    def _roll(self, state: WheeledState, pose: Transform, dt: float, want_speed: np.ndarray) -> Transform:
        """The wheels toward their speeds, and the body as they move it."""
        if self.dynamics:
            return self._step_dynamic(state, pose, dt, want_speed)
        state.speed = state.speed + np.clip(want_speed - state.speed, -self.max_accel * dt, self.max_accel * dt)
        state.roll = state.roll + state.speed / self.wheel_radius * dt
        state.twist = t = self.body_twist(state.steer, state.speed)
        x, y, z = pose.xyz
        roll, pitch, yaw_deg = pose.rpy_deg
        yaw = math.radians(yaw_deg)
        mid = yaw + 0.5 * t.wz * dt  # midpoint heading: exact on a circle to second order
        dx, dy = (t.vx * math.cos(mid) - t.vy * math.sin(mid)) * dt, (t.vx * math.sin(mid) + t.vy * math.cos(mid)) * dt
        self._count(state, t, dt)
        return Transform((x + dx, y + dy, z), (roll, pitch, math.degrees(yaw + t.wz * dt)))

    def _count(self, state: WheeledState, wheels: Twist, dt: float) -> None:
        """Odometry: the pose the wheels' own turning adds up to (what encoders give), slip or not."""
        o = state.odometry
        mid = o[2] + 0.5 * wheels.wz * dt
        state.odometry = o + np.array([(wheels.vx * math.cos(mid) - wheels.vy * math.sin(mid)) * dt,
                                       (wheels.vx * math.sin(mid) + wheels.vy * math.cos(mid)) * dt, wheels.wz * dt])

    # --- what the robot reports, and a real one's imperfection (Imperfection) -------------------------------------------
    @staticmethod
    def _commanded(state) -> bool:
        c = state.command
        return abs(c.vx) + abs(c.vy) + abs(c.wz) > 0.0

    def _report(self, state: WheeledState, dt: float, gain: float) -> None:
        """The robot's own angular velocity and its integral, and its steps: one starts when it moves from rest, and
        ends when every wheel stands still again."""
        state.reported_wz = gain * state.twist.wz
        state.reported_yaw = state.reported_yaw + state.reported_wz * dt
        travel = state.roll * self.wheel_radius
        if self._commanded(state) or float(np.max(np.abs(state.speed))) > 1e-4:
            state.moving = True
            return
        if state.moving:
            mark = state.step_mark if state.step_mark is not None else np.zeros_like(travel)
            state.last_step, state.steps = travel - mark, state.steps + 1
        state.moving, state.step_mark = False, travel.copy()

    def _draw(self, state: WheeledState, imp: Imperfection) -> None:
        """A step's own deviations: number ``draws`` of this drive's stream."""
        z = np.random.default_rng([int(imp.seed) % 2 ** 32, int(state.seed) % 2 ** 32, int(state.draws)]).standard_normal(2)
        state.ratio_draw, state.gain_draw = imp.ratio_sd * float(z[0]), imp.distance_gain + imp.distance_sd * float(z[1])
        state.draws, state.since_draw = state.draws + 1, 0.0

    def _gains(self, state: WheeledState, pose: Transform, imp: Imperfection) -> tuple[np.ndarray, float]:
        """Each wheel's share of the asymmetry (left 2 / (1 + r), right 2 r / (1 + r)) and the gain of them all: the
        distance gain while driving, the turn gain (and no asymmetry) turning in place."""
        if self._commanded(state):
            state.spinning = math.hypot(state.command.vx, state.command.vy) < 1e-9
        if state.draws == 0 or (self._commanded(state) and not state.moving) or state.since_draw >= imp.step_m - 1e-9:
            self._draw(state, imp)
        y = self.wheel_xy()[:, 1]
        if state.spinning:
            return np.ones(len(y)), imp.turn_gain
        r = max(imp.ratio_mean + state.ratio_draw + imp.field(state.scene_seed, pose.xyz[0], pose.xyz[1]), 1e-3)
        return np.where(y > 1e-9, 2.0 / (1.0 + r), np.where(y < -1e-9, 2.0 * r / (1.0 + r), 1.0)), state.gain_draw

    def _skid(self, steer: np.ndarray, speed: np.ndarray) -> np.ndarray:
        """The body twist (vx, vy, wz) wheel speeds along their headings make when the tyres give sideways: least
        squares over the rolling direction alone (four wheels at 0 degrees: a differential drive's turn)."""
        xy = self.wheel_xy()
        c, s = np.cos(steer), np.sin(steer)
        a = np.stack([c, s, -xy[:, 1] * c + xy[:, 0] * s], 1)
        return np.linalg.lstsq(a, speed, rcond=None)[0]

    @staticmethod
    def _bend(x0, y0, yaw0, x1, y1, yaw1, extra: np.ndarray, dt: float) -> tuple[float, float, float]:
        """A step from (x0, y0, yaw0) to (x1, y1, yaw1) with the twist ``extra`` (body frame) added: the step turned by
        half of the extra turn (its midpoint heading), the extra travel along the midpoint heading."""
        turn = float(extra[2]) * dt
        c, s = math.cos(0.5 * turn), math.sin(0.5 * turn)
        dx, dy = x1 - x0, y1 - y0
        mid = 0.5 * (yaw0 + yaw1 + turn)
        ex, ey = float(extra[0]) * dt, float(extra[1]) * dt
        return (x0 + c * dx - s * dy + math.cos(mid) * ex - math.sin(mid) * ey,
                y0 + s * dx + c * dy + math.sin(mid) * ex + math.cos(mid) * ey, yaw1 + turn)

    def _step_imperfect(self, state: WheeledState, pose: Transform, dt: float, want_speed: np.ndarray, imp: Imperfection) -> Transform:
        """The step of a drive with an imperfection: the wheels roll (kinematics or tyres) at the gain's speeds, the
        asymmetry is laid over their turning (what the encoders count) and the body turns by it as a differential
        drive would. The rolling model keeps its own speeds and twist: the asymmetry is taken off them before."""
        side, gain = self._gains(state, pose, imp)
        if state.side is not None:
            state.speed = state.speed / state.side
        if state.skid is not None:
            t = state.twist
            state.twist = Twist(t.vx - float(state.skid[0]), t.vy - float(state.skid[1]), t.wz - float(state.skid[2]))
        roll0, odo0 = state.roll.copy(), np.array(state.odometry, dtype=np.float64)
        new = self._roll(state, pose, dt, want_speed * gain)
        rolled = state.roll - roll0
        if not state.spinning:   # commanded travel, toward the next draw
            state.since_draw += float(np.mean(np.abs(rolled))) * self.wheel_radius / max(gain, 1e-9)
        state.roll, state.speed, state.side = roll0 + rolled * side, state.speed * side, side
        extra = self._skid(state.steer, (side - 1.0) * rolled * self.wheel_radius / dt) if dt > 0.0 else np.zeros(3)
        state.skid = extra
        t = state.twist
        state.twist = Twist(t.vx + float(extra[0]), t.vy + float(extra[1]), t.wz + float(extra[2]))
        o = state.odometry
        state.odometry = np.array(self._bend(odo0[0], odo0[1], odo0[2], float(o[0]), float(o[1]), float(o[2]), extra, dt))
        x, y, yaw = self._bend(pose.xyz[0], pose.xyz[1], math.radians(pose.rpy_deg[2]), new.xyz[0], new.xyz[1],
                               math.radians(new.rpy_deg[2]), extra, dt)
        return Transform((x, y, new.xyz[2]), (new.rpy_deg[0], new.rpy_deg[1], math.degrees(yaw)))

    def encoder_report(self, state) -> dict:
        """What the robot's own encoders say: per wheel (``wheels``) the travel its turning adds up to since spawn
        (``travel_m``), its steering angle (``steer_deg``), its rpm and rim speed; the robot's reported angular velocity
        (``reported_wz``, rad/s) and its integral (``reported_yaw_deg``); the steps from rest to rest made (``steps``),
        the last one (``last_step``) and the one under way (``step_now``), each as ``step_summary`` gives it."""
        r = self.wheel_radius
        travel = state.roll * r
        mark = state.step_mark if state.step_mark is not None else np.zeros_like(travel)
        return {"wheels": [n for n, _ in self.wheel_names()], "travel_m": [float(v) for v in travel],
                "steer_deg": [math.degrees(float(v)) if self.steers() else 0.0 for v in state.steer],
                "rpm": [float(v) / (2.0 * math.pi * r) * 60.0 for v in state.speed], "speed": [float(v) for v in state.speed],
                "reported_wz": float(state.reported_wz), "reported_yaw_deg": math.degrees(float(state.reported_yaw)),
                "steps": int(state.steps), "last_step": None if state.last_step is None else self.step_summary(state.last_step),
                "step_now": self.step_summary(travel - mark) if state.moving else None}

    def step_summary(self, travel) -> dict:
        """A step as the wheels' travel tells it (how the real robot's logs were read): each wheel's travel, the mean
        (``distance_m``), the right wheels' over the left ones' (``ratio``; None while the left ones stand), and the
        heading change the difference makes over the track, left positive (``yaw_deg``, odometric)."""
        travel = np.asarray(travel, dtype=np.float64)
        y = self.wheel_xy()[:, 1]
        left, right = y > 1e-9, y < -1e-9
        out = {"travel_m": [float(v) for v in travel], "distance_m": float(travel.mean()), "ratio": None, "yaw_deg": 0.0}
        if left.any() and right.any():
            lt, rt = float(travel[left].mean()), float(travel[right].mean())
            out["ratio"] = rt / lt if abs(lt) > 1e-9 else None
            out["yaw_deg"] = math.degrees((rt - lt) / float(y[left].mean() - y[right].mean()))
        return out

    def _step_dynamic(self, state: WheeledState, pose: Transform, dt: float, want_speed: np.ndarray) -> Transform:
        """A planar rigid body on its tyres. Each tyre pushes against its slip over the ground (rim speed minus the
        contact point's speed along the wheel, and all of the contact point's speed across it) with a force that grows
        with the slip up to ``mu`` times its load, in the slip's direction (so driving and cornering share one
        friction circle). The drives hold their speed setpoints with a torque limit. Loads are static
        (``load_share``); casters carry theirs without friction."""
        xy, r, g = self.wheel_xy(), self.wheel_radius, 9.81
        mass, n_wheels = self.mass, len(xy)
        inertia = self.yaw_inertia if self.yaw_inertia is not None else mass * (self.size[0] ** 2 + self.size[1] ** 2) / 12.0
        load = mass * g * self.load_share()[:n_wheels]
        x, y, z = pose.xyz
        roll, pitch, yaw_deg = pose.rpy_deg
        yaw = math.radians(yaw_deg)
        ground = state.ground
        if ground is not None:  # the grip under each wheel, where it stands at the start of the step
            c0, s0 = math.cos(yaw), math.sin(yaw)
            state.mu = np.array([ground.friction(x + c0 * px - s0 * py, y + s0 * px + c0 * py) for px, py in xy])
        elif state.mu is None:
            state.mu = np.full(n_wheels, 0.6)
        grip = state.mu * load
        cs, sn = np.cos(state.steer), np.sin(state.steer)
        vx, vy, wz = state.twist.vx, state.twist.vy, state.twist.wz
        omega = state.speed / r
        n = max(1, int(math.ceil(dt / self.substep)))
        h = dt / n
        ramp = self.max_accel * h
        trace = np.empty((n, 4))  # (time into the step, x, y, yaw) after each substep: what an IMU at high rate integrates
        # Plain floats, wheel by wheel: numpy on four numbers costs far more than the arithmetic (16 ms a tick against 2).
        gain, limit, eps2 = self.drive_gain, self.motor_torque, self.slip_speed ** 2
        q, qg, iw = h / self.wheel_inertia, h / self.wheel_inertia * self.drive_gain, self.wheel_inertia
        wheels = [tuple(map(float, v)) for v in zip(xy[:, 0], xy[:, 1], cs, sn, grip, np.broadcast_to(want_speed, n_wheels))]
        sp, om, tot = [float(v) for v in state.setpoint], [float(v) for v in omega], [0.0] * n_wheels
        slip = [0.0] * n_wheels
        vx, vy, wz, yaw = float(vx), float(vy), float(wz), float(yaw)
        for i in range(n):
            sfx = sfy = moment = 0.0
            for j, (px, py, c, s, gr, want) in enumerate(wheels):
                d = want - sp[j]
                sp[j] = p = sp[j] + (ramp if d > ramp else -ramp if d < -ramp else d)
                w = om[j]
                cx, cy = vx - wz * py, vy + wz * px                       # the contact point's velocity (base frame)
                along, across = cx * c + cy * s, -cx * s + cy * c
                k = gr / math.sqrt((r * w - along) ** 2 + across ** 2 + eps2)   # force per unit of slip speed
                # the wheel's speed with the tyre's pull and the drive's torque taken at the new speed (stable for stiff tyres
                # and for a strong drive on a light wheel); a drive at its torque limit pushes with that
                tyre = h * r * r * k / iw
                free = (w + q * (gain * p / r + r * k * along)) / (1.0 + tyre + qg)
                torque = gain * (p / r - free)
                if abs(torque) > limit:
                    free = (w + q * (math.copysign(limit, torque) + r * k * along)) / (1.0 + tyre)
                om[j] = w = free
                tot[j] += w
                fa, fc = k * (r * w - along), -k * across
                fx, fy = fa * c - fc * s, fa * s + fc * c
                sfx, sfy, moment = sfx + fx, sfy + fy, moment + px * fy - py * fx
                if i == n - 1:
                    slip[j] = math.hypot(r * w - along, across)
            ax, ay, alpha = sfx / mass + wz * vy, sfy / mass - wz * vx, moment / inertia
            vx, vy, wz = vx + h * ax, vy + h * ay, wz + h * alpha
            mid = yaw + 0.5 * wz * h
            x += (vx * math.cos(mid) - vy * math.sin(mid)) * h
            y += (vx * math.sin(mid) + vy * math.cos(mid)) * h
            yaw += wz * h
            trace[i] = ((i + 1) * h, x, y, yaw)
        tot = np.array(tot)
        state.setpoint, state.roll = np.array(sp), state.roll + tot * h
        enc = self.body_twist(state.steer, r * tot)   # the wheels' own twist, summed (linear in the speeds, the steering holds over the step)
        encoder = np.array([enc.vx, enc.vy, enc.wz])
        state.trace = trace
        state.speed = r * np.array(om)
        state.twist = Twist(vx, vy, wz)
        state.slip = np.array(slip)
        self._count(state, Twist(*(encoder / n)), dt)
        return Transform((x, y, z), (roll, pitch, math.degrees(yaw)))

    # --- frames ------------------------------------------------------------------------------------------------------
    def link_frames(self, state: WheeledState | None) -> dict:
        """``base_link``: on the floor under the centre (x forward). ``chassis``: the body's centre. ``top_plate``: the
        centre of its top, where equipment is bolted. ``steer_*`` (a steered wheel's module, turning about z) and
        ``wheel_*`` (a wheel, turning about its axle, y)."""
        n = len(self.wheel_xy())
        steer = state.steer if state is not None else np.zeros(n)
        roll = state.roll if state is not None else np.zeros(n)
        out = {"base_link": np.eye(4)}
        out["chassis"] = Transform((0.0, 0.0, (self.clearance + self.size[2]) / 2.0)).matrix()
        out["top_plate"] = Transform((0.0, 0.0, self.size[2])).matrix()
        for (name, _), (x, y), s, r in zip(self.wheel_names(), self.wheel_xy(), steer, roll):
            m = np.eye(4)
            m[:3, :3] = rpy_matrix(0.0, 0.0, float(s))
            m[:3, 3] = (x, y, self.wheel_radius)
            if self.steers():
                out[f"steer_{name}"] = m
            w = m.copy()
            w[:3, :3] = m[:3, :3] @ rpy_matrix(0.0, float(r), 0.0)
            out[f"wheel_{name}"] = w
        return out


@dataclass
class FourWheelSteering(WheeledDrive):
    """Four independently steered and driven wheels, in the order front left, front right, rear left, rear right."""
    wheelbase: float = 0.5
    track: float = 0.4
    steering_speed_limit: float | None = None   # m/s once the steering command is past ``steering_slow_deg``
    steering_slow_deg: float = 20.0
    max_ackermann_deg: float = 40.0     # the inner wheel, front-and-rear Ackermann mode
    max_steer_deg: float = 90.0         # a steering module's range to either side (the oblique mode's)

    def wheel_xy(self) -> np.ndarray:
        a, b = self.wheelbase / 2.0, self.track / 2.0
        return np.array([[a, b], [a, -b], [-a, b], [-a, -b]])

    def wheel_names(self):
        return [("fl", "앞 왼쪽"), ("fr", "앞 오른쪽"), ("rl", "뒤 왼쪽"), ("rr", "뒤 오른쪽")]

    def steers(self) -> bool:
        return True

    def capabilities(self) -> dict:
        return dict(super().capabilities(), lateral=True, steer_deg=self.max_ackermann_deg)

    def intent(self, forward=0.0, turn=0.0, side=0.0, speed=0.5, steer_deg=20.0):
        from .robots import RangerControl
        if side:
            return RangerControl("lateral", side * min(speed, self.steering_speed_limit or self.max_speed))
        if forward:
            return RangerControl("ackermann", forward * speed, turn * steer_deg)
        return RangerControl("spin", angular=turn * 1.0) if turn else Twist()

    def control(self, body: dict):
        from .robots import RangerControl
        mode = str(body.get("mode", "ackermann"))
        if mode in ("twist", "drive"):
            return super().control(dict(body, mode=mode))
        c = RangerControl(mode, float(body.get("linear", 0.0)), float(body.get("steering_deg", 0.0)), float(body.get("angular", 0.0)))
        c.twist(self.wheelbase, self.track)  # an unknown mode fails here
        return c

    def to_twist(self, control) -> Twist:
        return control if isinstance(control, Twist) else control.twist(self.wheelbase, self.track, self)

    def wheel_targets(self, twist: Twist, steer_now: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """A wheel drives either way, so of the two ways to make a velocity (angle, speed) and (angle + 180 deg,
        -speed) the one nearer its present angle within the steering range is taken; a wheel that should stand still
        keeps its angle."""
        xy = self.wheel_xy()
        v = np.stack([twist.vx - twist.wz * xy[:, 1], twist.vy + twist.wz * xy[:, 0]], 1)
        speed = np.hypot(v[:, 0], v[:, 1])
        angle = np.arctan2(v[:, 1], v[:, 0])
        steer, out = steer_now.copy(), np.zeros(4)
        lim = math.radians(self.max_steer_deg) + 1e-9
        for i in range(4):
            if speed[i] < 1e-6:
                continue
            options = [(angle[i], speed[i]), (angle[i] - math.copysign(math.pi, angle[i]), -speed[i])]
            options = [o for o in options if abs(o[0]) <= lim] or [(float(np.clip(angle[i], -lim, lim)), speed[i])]
            steer[i], out[i] = min(options, key=lambda o: abs(o[0] - steer_now[i]))
        return steer, out

    def visuals(self) -> dict:
        from .robots import Visual
        if self.link_visuals is not None:
            return {link: list(vs) for link, vs in self.link_visuals.items() if vs}
        L, W, H = self.size
        body_h = H - self.clearance - 0.03
        dark, grey, tyre = ("plastic", (0.05, 0.05, 0.06), 0.35), ("metal", (0.75, 0.76, 0.78), 0.3), ("rubber", (0.03, 0.03, 0.03), 0.6)
        out = {"chassis": [Visual("box", (L - 2.2 * self.wheel_radius, self.track - self.wheel_width - 0.04, body_h),
                                  Transform((0.0, 0.0, -0.015)), dark)],
               "top_plate": [Visual("box", (L - 0.2, W - 0.14, 0.03), Transform((0.0, 0.0, -0.015)), grey)]}
        for name, _ in self.wheel_names():
            out[f"steer_{name}"] = [Visual("box", (0.06, 0.05, 0.10), Transform((0.0, 0.0, self.wheel_radius + 0.05)), grey)]
            out[f"wheel_{name}"] = [Visual("cylinder", (self.wheel_radius, self.wheel_width), Transform(), tyre),
                                    Visual("box", (0.02, self.wheel_width + 0.004, self.wheel_radius), Transform(), grey)]
        return out


@dataclass
class DifferentialDrive(WheeledDrive):
    """Two driven wheels on one axle (left, right) through the base frame's origin, and casters. It turns by their
    difference and does not move sideways. ``radius``: a round body's (its footprint), else ``size`` is the outline."""
    track: float = 0.3
    casters: tuple = ((0.12, 0.0),)     # contact points (x, y) that carry load and roll freely any way
    radius: float | None = None

    def wheel_xy(self) -> np.ndarray:
        return np.array([[0.0, self.track / 2.0], [0.0, -self.track / 2.0]])

    def wheel_names(self):
        return [("left", "왼쪽"), ("right", "오른쪽")]

    def caster_xy(self) -> np.ndarray:
        return np.asarray(self.casters, dtype=np.float64).reshape(-1, 2)

    def footprint(self) -> np.ndarray:
        if self.radius is None:
            return super().footprint()
        a = np.arange(16) * (2.0 * math.pi / 16)
        return np.stack([np.cos(a), np.sin(a)], 1) * self.radius / math.cos(math.pi / 16)   # around the circle, not in it

    def limit(self, t: Twist) -> Twist:
        """No sideways motion; the spin up to its limit; then no wheel over the top speed, the curve's radius kept."""
        t = Twist(t.vx, 0.0, max(-self.max_spin, min(self.max_spin, t.wz)))
        fastest = abs(t.vx) + abs(t.wz) * self.track / 2.0
        k = min(1.0, self.max_speed / fastest) if fastest > 0.0 else 1.0
        return Twist(t.vx * k, 0.0, t.wz * k)

    def wheel_targets(self, twist: Twist, steer_now: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        half = self.track / 2.0
        return np.zeros(2), np.array([twist.vx - twist.wz * half, twist.vx + twist.wz * half])

    def visuals(self) -> dict:
        from .robots import Visual
        dark, tyre = ("plastic", (0.05, 0.05, 0.06), 0.4), ("rubber", (0.03, 0.03, 0.03), 0.6)
        wheels = {f"wheel_{n}": [Visual("cylinder", (self.wheel_radius, self.wheel_width), Transform(), tyre)] for n, _ in self.wheel_names()}
        if self.link_visuals is not None:
            return {**wheels, **{link: list(vs) for link, vs in self.link_visuals.items() if vs}}
        h = self.size[2] - self.clearance
        body = Visual("cylinder", (self.radius, h), Transform((0.0, 0.0, 0.0), (90.0, 0.0, 0.0)), dark) if self.radius else \
            Visual("box", (self.size[0], self.size[1], h), Transform(), dark)
        return {"chassis": [body], **wheels}
