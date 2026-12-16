"""Hardware in the simulator: robots, cameras and sensors defined in Python and attached to one another.

    from opticalnav_sim import hw
    world = hw.World()
    robot = world.spawn(hw.robots.RangerMini2(), at=hw.pose2d(1.0, 2.0))
    cam = world.spawn(hw.cameras.LucidTDR054S(), attach_to=robot, link="top_plate",
                      mount=hw.Transform((0.2, 0.0, 0.1), (0.0, 8.0, 0.0)))

See docs/hardware_platform_plan.md.
"""
from . import calibration, cameras, config, drive, emitter, events, ground, isp, lights, optics, rigs, robots, sensing, sensor, urdf
from .actor import Actor, Spec, World
from .ground import Ground
from .robots import RangerControl, Twist
from .sim import Frame, SimWorld
from .transform import Transform, camera_to_world, pose2d, to_mitsuba

__all__ = ["Actor", "Frame", "Ground", "RangerControl", "SimWorld", "Spec", "Transform", "Twist", "World", "camera_to_world", "calibration", "cameras",
           "config", "drive", "events", "ground", "isp", "lights", "optics", "pose2d", "rigs", "robots", "sensing", "sensor", "to_mitsuba", "urdf"]
