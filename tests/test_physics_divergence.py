"""A world MuJoCo declared unstable says so: a step raises ``PhysicsDiverged`` and a run ends as a fault.

``mj_step`` resets the whole world (every body at the model's initial state, the clock at zero) when a joint
position, velocity or acceleration is NaN, inf or beyond 1e10, and only prints a warning. Each test here plants such
a value, as a contact that blew up leaves one, so the next step is the one that diverges.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from strands_robots import Robot, Simulation
from strands_robots.simulation import PhysicsDiverged

PAN = {"shoulder_pan": 0.2}


def _diverge(sim: Simulation, field: str = "qvel", index: int = 0, value: float = 1e12) -> None:
    getattr(sim.backend.data, field)[index] = value


def _world() -> tuple[Simulation, Robot]:
    sim = Simulation()
    arm = Robot("so101", sim=sim)
    sim.add_object("cube", shape="box", position=[0.3, 0.0, 0.02], size=[0.015] * 3)
    sim.add_object("ball", shape="sphere", position=[0.3, 0.2, 0.02], size=[0.02] * 3)
    return sim, arm


@pytest.mark.parametrize(
    ("field", "index", "value", "named"),
    [
        ("qvel", 0, 1e12, "joint velocity at joint 'so101/1' of body 'so101/shoulder'"),
        ("qpos", 0, np.nan, "joint position at joint 'so101/1' of body 'so101/shoulder'"),
        ("qpos", -8, np.inf, "joint position at joint 'cube/free' of body 'cube'"),  # qpos 12; dof 12 is the ball's
        ("qvel", -6, 1e12, "joint velocity at joint 'ball/free' of body 'ball'"),  # dof 12; qpos 12 is the cube's
        ("qfrc_applied", 0, 1e30, "joint acceleration at joint 'so101/1' of body 'so101/shoulder'"),
    ],
    ids=["velocity", "position", "free-joint-position", "free-joint-velocity", "acceleration"],
)
def test_a_step_that_diverges_raises_and_names_the_joint(field, index, value, named):
    sim, _ = _world()
    sim.step(50)
    _diverge(sim, field, index, value)
    with pytest.raises(PhysicsDiverged) as err:  # main: returns None with sim.time back near zero
        sim.step(5)
    text = str(err.value)
    assert "diverged after t=0.100 s" in text and named in text and "Call sim.reset()" in text
    assert sim.time < 0.1  # MuJoCo reset the world: its clock went back, which the error says


def test_a_world_steps_again_after_reset_and_reports_the_next_divergence():
    sim, arm = _world()
    _diverge(sim)
    with pytest.raises(PhysicsDiverged):
        arm.act(PAN)  # the developer's own act raises it too
    sim.reset()
    for _ in range(50):
        arm.act(PAN)
    assert sim.time == pytest.approx(1.0) and arm.observe()["shoulder_pan"] == pytest.approx(0.2, abs=0.02)
    _diverge(sim)
    with pytest.raises(PhysicsDiverged, match=r"after t=1\.000 s"):
        sim.step(1)


def test_a_divergence_nobody_handled_is_reported_once_and_the_next_one_again():
    sim, _ = _world()
    _diverge(sim)
    with pytest.raises(PhysicsDiverged):
        sim.step(1)
    sim.step(20)  # MuJoCo leaves its count at 1 after its reset: read as a new divergence, every step would raise
    _diverge(sim)
    with pytest.raises(PhysicsDiverged):  # and compared with a count read before the step, this one would pass
        sim.step(1)


def test_a_model_with_mujocos_reset_disabled_is_told_its_state_is_unusable():
    import mujoco

    sim, _ = _world()
    sim.backend.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET  # no public option sets this
    _diverge(sim, "qpos", 0, np.nan)
    with pytest.raises(PhysicsDiverged, match="its reset is disabled on this model"):
        sim.step(1)
    sim.reset()
    sim.step(10)  # reset() clears the NaN, and the world steps again


def test_a_run_ends_as_a_fault_at_the_tick_that_diverged():
    sim, arm = _world()
    sim.step(100)  # the world's clock is not at zero when the run starts
    calls = []

    def policy(obs):
        calls.append(obs.t)
        if len(calls) == 6:
            _diverge(sim)
        return PAN

    res = arm.run(policy, hz=50, steps=20)
    assert (res.stopped_by, res.steps, len(calls)) == ("fault", 5, 6)  # main: ("steps", 20, 20), fault None
    assert "the physics diverged after t=0.300 s" in res.fault
    assert res.seconds == pytest.approx(0.1) and res.hz_achieved == pytest.approx(50)  # the five ticks that ran


def test_a_run_that_diverges_on_its_first_tick_ran_for_no_time():
    sim, arm = _world()

    def policy(obs):
        _diverge(sim)
        return PAN

    res = arm.run(policy, hz=50, steps=20)  # the world's clock is at zero, so the reset clock is ahead of the read
    assert (res.stopped_by, res.steps, res.seconds, res.hz_achieved) == ("fault", 0, 0.0, 0.0)


def test_a_held_tick_that_diverges_ends_the_run_as_a_fault():
    sim, arm = _world()
    calls = []

    def policy(obs):
        calls.append(1)
        if len(calls) == 4:
            _diverge(sim)
            return None  # a hold: nothing is written, the world still steps its period
        return PAN

    res = arm.run(policy, hz=50, steps=20)
    assert (res.stopped_by, res.steps) == ("fault", 3) and "diverged" in res.fault


def test_lockstep_ends_for_every_robot_when_the_world_diverges():
    sim = Simulation()
    a, b = Robot("so101", sim=sim), Robot("so101", sim=sim, position=[0.0, 0.6, 0.0])
    sim.step(100)
    calls = []

    def policy(obs):
        calls.append(1)
        if len(calls) == 4:
            _diverge(sim)
        return PAN

    res = sim.run({a: policy, b: lambda obs: PAN}, hz=50, steps=20)
    for r in (a, b):  # main: both "steps", 20 steps, fault None
        assert (res[r.id].stopped_by, res[r.id].steps) == ("fault", 3) and "diverged" in res[r.id].fault
        assert res[r.id].seconds == pytest.approx(0.06)


def test_a_real_robot_goes_on_when_its_twins_world_diverges(caplog):
    real = Robot("so101", driver="memory", twin=True)
    world = real.twin.sim
    calls = []

    def policy(obs):
        calls.append(1)
        if len(calls) == 2:
            _diverge(world)
            return None  # a hold: the twin's world still steps its period, and diverges there
        return {"shoulder_pan": 0.1}

    with caplog.at_level(logging.WARNING, logger="strands_robots.robot.twin"):
        _diverge(world)
        obs = real.act({"shoulder_pan": 0.3})  # the bus write stands; the twin's world reset itself underneath
        assert obs["shoulder_pan"] == pytest.approx(0.3, abs=1e-3)
        assert real.twin.observe()["shoulder_pan"] == pytest.approx(0.3, abs=0.02)  # placed again at the measurement
        res = real.run(policy, hz=200, steps=5)
    assert (res.stopped_by, res.steps, res.holds) == ("steps", 5, 1)
    assert len([r for r in caplog.records if "the physics diverged" in r.getMessage()]) == 2  # the act, then the hold
    real.close()
