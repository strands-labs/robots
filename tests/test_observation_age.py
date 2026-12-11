"""How old a camera frame was when a tick read it: ``Observation.image_age_s`` and ``RunResult``'s age fields.

Frames age on their own: a fake device stops delivering on request, and the capture thread keeps the last frame it got,
as a real camera that stalls does. Ages are checked as ranges (a sleep is a lower bound), never as exact numbers.
"""

from __future__ import annotations

import dataclasses
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
from test_drivers import make_driver

from strands_robots import Observation, Robot, Simulation
from strands_robots.mesh import wire
from strands_robots.mesh.codec import observation_from_dict, observation_to_dict
from strands_robots.mesh.remote import RemoteBody
from strands_robots.robot.drivers import cameras as mod
from strands_robots.robot.drivers.cameras import Cameras
from strands_robots.robot.run.age import BINS, AgeStats
from strands_robots.tools.wire import json_safe


class _Cam:
    """A 64x48 device. ``stalled`` holds the indexes that deliver no more frames: their last frame just ages."""

    stalled: set[int] = set()

    def __init__(self, index, spec):
        self.index = index

    def read(self):
        time.sleep(0.002)
        return None if self.index in _Cam.stalled else np.full((48, 64, 3), 7, np.uint8)

    def close(self):
        pass


@pytest.fixture
def cam(monkeypatch):
    _Cam.stalled = set()
    monkeypatch.setattr(mod, "_CVCapture", _Cam)
    return _Cam


ONE = {"front": {"index": 0, "width": 64, "height": 48}}
TWO = {**ONE, "wrist": {"index": 1, "width": 64, "height": 48}}


def test_a_read_fixes_each_frames_age_while_ages_keeps_growing(cam):
    cams = Cameras(ONE)
    cams.open()
    assert cams.image_ages() is None  # nothing read yet: no age to report
    cam.stalled = {0}
    time.sleep(0.15)
    cams.read()
    first = cams.image_ages()
    assert first is not None and 0.1 <= first["front"] < 0.9
    time.sleep(0.1)
    assert cams.image_ages() == first  # fixed by the read it describes
    assert cams.ages()["front"] >= first["front"] + 0.09  # ``ages()`` counts from now
    cams.close()


def test_a_camera_that_stopped_delivering_reads_none_and_has_no_frame(cam):
    cams = Cameras(TWO, max_age_s=0.2)
    cams.open()
    cam.stalled = {1}
    time.sleep(0.4)
    frames = cams.read()
    ages = cams.image_ages()
    assert set(frames) == {"front"} and ages is not None
    assert ages["wrist"] is None and ages["front"] is not None and ages["front"] >= 0.0  # front was kept: fresh
    cams.close()


def test_a_frame_stamped_after_the_read_began_is_age_zero(cam, monkeypatch):
    cams = Cameras(ONE)
    cams.open()
    frame = np.zeros((48, 64, 3), np.uint8)
    monkeypatch.setattr(mod.Grabber, "latest", lambda self: (frame, time.monotonic() + 5.0))  # landed mid-read
    cams.read()
    assert cams.image_ages() == {"front": 0.0}
    monkeypatch.undo()
    cams.close()


def test_observe_carries_ages_only_when_images_were_read(cam):
    d, _ = make_driver()
    d.cameras = Cameras(TWO)  # a replaced Cameras is the one that answers
    arm = Robot("so101", driver=d, twin=False)
    with_images = arm.observe()
    assert set(with_images.image_age_s) == {"front", "wrist"}
    assert all(0.0 <= v < 1.0 for v in with_images.image_age_s.values())
    assert arm.observe(images=False).image_age_s is None  # no read: no age, not the last read's
    arm.close()


def test_a_body_that_reports_no_ages_leaves_it_none():
    assert Robot("so101").observe().image_age_s is None  # a simulated body
    d, _ = make_driver()  # a Feetech driver with no cameras
    arm = Robot("so101", driver=d, twin=False)
    assert arm.observe().image_age_s is None
    arm.close()


def test_age_is_not_part_of_an_observations_equality_and_survives_with_joints():
    arm = Robot("so101")
    obs = arm.observe()
    aged = dataclasses.replace(obs, image_age_s={"front": 0.08})
    assert aged == obs and hash(aged) == hash(obs)
    assert aged.with_joints(obs.joints.positions).image_age_s == {"front": 0.08}
    assert Observation.__dataclass_fields__["image_age_s"].compare is False


def test_a_run_reports_the_age_of_the_frames_it_read(cam):
    d, _ = make_driver()
    d.cameras = Cameras(TWO)
    arm = Robot("so101", driver=d, twin=False)
    res = arm.run(lambda o: o.joints.positions, hz=50, steps=10)
    assert res.image_ticks == 10 and res.dropped_frames == 0
    assert 0.0 < res.obs_age_p50_s <= res.obs_age_p99_s < 1.0
    arm.close()


def test_ticks_that_read_no_image_leave_the_age_fields_empty(cam):
    class Chunk:  # a chunked policy replaying its chunk: no frame is taken
        def needs_observation(self, *, instruction=None):
            return False

        def act(self, obs, instruction=None):
            return obs.joints.positions

        def reset(self):
            pass

    d, _ = make_driver()
    d.cameras = Cameras(ONE)
    arm = Robot("so101", driver=d, twin=False)
    res = arm.run(Chunk(), hz=50, steps=5)
    assert res.steps == 5 and res.image_ticks == 0 and res.obs_age_p50_s is None and res.late_frames == 0
    arm.close()
    sim = Robot("so101").run(lambda o: o.joints.positions, hz=50, steps=3)
    assert sim.image_ticks == 0 and sim.obs_age_p99_s is None and sim.dropped_frames == 0


def test_a_lockstep_world_run_leaves_the_age_fields_empty():
    sim = Simulation()
    a, b = Robot("so101", sim=sim, id="a"), Robot("so101", sim=sim, id="b", position=(0.5, 0, 0))
    res = sim.run({a: lambda o: {}, b: lambda o: {}}, steps=3)
    assert all(r.image_ticks == 0 and r.obs_age_p50_s is None and r.dropped_frames == 0 for r in res.values())
    sim.close()


@pytest.mark.parametrize(
    "bad", ["abc", [1.0], 5, {"front": "x"}, {"front": -1.0}, {"front": True}, {"front": float("inf")}, {}]
)
def test_a_peers_malformed_ages_are_dropped_on_arrival(bad):
    d = {**observation_to_dict(Robot("so101").observe()), "image_age_s": bad}
    assert observation_from_dict(d).image_age_s is None
    d["image_age_s"] = {"front": 0.04, "wrist": None}
    assert observation_from_dict(d).image_age_s == {"front": 0.04, "wrist": None}


@pytest.mark.parametrize("bad", ["abc", [1.0], 5, {"front": "x"}, {"front": -9.0}, {"front": -99999.0}, {"a": True}])
def test_age_stats_never_raise_on_what_a_body_reports(bad):
    s = AgeStats(0.05)
    s.add(bad)  # a string, a list or an int is no report; a bad or negative value is a dropped frame or age 0
    assert s.result()["obs_age_p50_s"] in (None, 0.001)


def test_run_result_keeps_its_positional_order():
    from strands_robots.robot.run.result import RunResult

    r = RunResult(1, 2.0, 3.0, 4.0, "steps", None, None, "f", 5, 6.0, 7.0, 8, 9.0)
    assert (r.holds, r.held_seconds, r.image_ticks, r.obs_age_p50_s) == (8, 9.0, 0, None)


def test_age_stats_quantiles_late_and_dropped_frames():
    s = AgeStats(late_s=0.05)
    for age in [0.01] * 98 + [0.2, 0.3]:  # the oldest delivered frame of each tick
        s.add({"front": age, "wrist": 0.0})
    s.add({"front": None, "wrist": None})  # every camera dropped: a tick, no age sample
    s.add(None)  # no image read: nothing
    s.add({})
    out = s.result()
    assert out["image_ticks"] == 101 and out["dropped_frames"] == 2
    assert out["late_frames"] == 2  # per frame: the two 0.2 and 0.3 s ones
    assert out["obs_age_p50_s"] == pytest.approx(0.011, abs=0.002)
    assert out["obs_age_p99_s"] == pytest.approx(0.201, abs=0.002)  # the 99th of 100 samples is the 0.2 s one
    s2 = AgeStats(0.05)
    s2.add({"front": 99.0})
    s2.add({"front": float("nan")})  # a non-finite age is not a sample
    assert s2.hist.size == BINS + 1 and s2.result()["obs_age_p50_s"] == pytest.approx(BINS * 0.001)
    assert AgeStats(0.05).result()["obs_age_p50_s"] is None


def test_ages_cross_the_agent_tool_and_the_mesh_wire():
    arm = Robot("so101")
    ages = {"front": 0.08, "wrist": None}
    obs = dataclasses.replace(arm.observe(), image_age_s=ages)
    assert json.loads(json.dumps(json_safe(obs)))["image_age_s"] == ages
    assert "image_age_s" not in json_safe(arm.observe())  # nothing to say: the key is absent, not null
    sent = wire.decode(wire.encode(observation_to_dict(obs, images=True)))
    assert observation_from_dict(sent).image_age_s == ages
    assert observation_from_dict(wire.decode(wire.encode(observation_to_dict(obs)))).image_age_s is None


def test_a_remote_body_passes_on_the_ages_its_device_measured():
    arm = Robot("so101")
    seen = dataclasses.replace(arm.observe(), image_age_s={"front": 0.04})
    mesh = SimpleNamespace(tenant="lab", invoke=lambda device, verb, **kw: seen)
    body = RemoteBody(mesh, "dev", tuple(arm.description.action_keys), images=True)
    assert body.image_ages() is None  # before any observe
    body.read()
    assert body.image_ages() == {"front": 0.04}
    quiet = RemoteBody(mesh, "dev", tuple(arm.description.action_keys), images=False)
    quiet.read()
    assert quiet.image_ages() is None


def test_age_stats_memory_is_fixed_however_long_the_run():
    s = AgeStats(0.05)
    size = s.hist.nbytes
    for i in range(20000):
        s.add({"front": (i % 90) / 1000})
    assert s.hist.nbytes == size and s.ticks == 20000
