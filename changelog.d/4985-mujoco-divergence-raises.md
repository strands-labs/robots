### Fixed: a MuJoCo world that diverged says so instead of stepping on from a reset

When a joint position, velocity or acceleration is NaN, inf or beyond 1e10, `mj_step` resets the whole world (every
robot and object back at the model's initial state, actuator targets cleared, the clock at zero), goes on stepping
from there, and reports it only as a `WARNING` on stderr. `MuJoCoBackend.step` passed that through: `sim.step()` and
`robot.act()` returned normally, and `Robot.run` ended with `stopped_by="steps"`, `fault=None` and a `seconds` that
counted from the reset. Measured on `main` (macOS arm64) with an SO-101 pressing a 20 g cube after
`sim.randomize(target="cube", friction=(0.2, 2.0), mass=(0.5, 5.0), seed=2)`: a 60-step run diverged twice and
reported 60 steps and 1.218 s for 2.04 s commanded. 0.5.3 reported this case (#4399); the 0.6.0 rewrite did not
carry the check over.

`MuJoCoBackend.step` now reads MuJoCo's three instability counts after its steps and raises `PhysicsDiverged`
(exported from `strands_robots.simulation`), which names the joint and body MuJoCo flagged and says to call
`sim.reset()`. `sim.step()`, `sim.control_step()` and a simulated `robot.act()` raise it. `Robot.run` and
`Simulation.run` end with `stopped_by="fault"` and the message in `fault`, at the tick that diverged; `seconds`
counts the ticks that ran before it, and a recorded episode is dropped as for any fault. A real robot's write never
fails on its twin: a twin's world that diverges is logged as a warning and the robot goes on. The counts are zeroed
when reported, because MuJoCo leaves the flagged one at 1 after its reset. The check is one read per `step` call:
about 0.5 us, under 2% of a control step of one SO-101. Newton and Isaac Sim are unchanged.
