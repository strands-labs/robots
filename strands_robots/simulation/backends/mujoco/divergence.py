"""Say so when MuJoCo declares the physics unstable: ``mj_step`` resets the whole world and only prints it.

Every step, ``mj_step`` checks ``qpos``, ``qvel`` and ``qacc``. When one holds a NaN, an inf or a value beyond
``mjMAXVAL`` (1e10) it resets ALL of ``MjData`` (every robot and object back to the model's initial state, the
actuator targets cleared, the clock at zero), goes on stepping from there, and reports it only as a ``WARNING`` on
stderr and a count in ``data.warning``. A caller that stepped through that saw nothing wrong and a clock that ran
backwards. ``check`` turns the count into ``PhysicsDiverged``.
"""

from __future__ import annotations

import mujoco
import numpy as np

from ...backend import PhysicsDiverged

_QPOS = int(mujoco.mjtWarning.mjWARN_BADQPOS)
_QVEL = int(mujoco.mjtWarning.mjWARN_BADQVEL)
_QACC = int(mujoco.mjtWarning.mjWARN_BADQACC)
_CHECKS = {_QPOS: "joint position", _QVEL: "joint velocity", _QACC: "joint acceleration"}  # what mj_step checks


def check(model: mujoco.MjModel, data: mujoco.MjData, *, since: float) -> None:
    """Raise ``PhysicsDiverged`` if MuJoCo declared ``data`` unstable in the steps taken since world time ``since``.

    The three counts are zeroed as they are reported. MuJoCo's reset zeroes every count and then adds one for the
    check that fired, so that count stays at 1: left there, the steps after an ignored divergence would report it
    again. A count is therefore above zero only for a divergence nobody was told about yet; ``Simulation.reset``
    and every scene rebuild start from zero as well.
    """
    counts = data.warning.number  # a view on MjData, read once per call, not once per physics step
    if not (counts[_QPOS] or counts[_QVEL] or counts[_QACC]):
        return
    fired = next(w for w in _CHECKS if counts[w])
    where = _where(model, fired, int(data.warning.lastinfo[fired]))
    for w in _CHECKS:
        counts[w] = 0
    if model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_AUTORESET:
        outcome = "its reset is disabled on this model, so the state is no longer usable"
    else:
        outcome = (
            "reset the whole world (every robot and object back at the model's initial state, actuator targets "
            "cleared, the clock at zero), so the world is not a continuation of what ran"
        )
    raise PhysicsDiverged(
        f"the physics diverged after t={since:.3f} s: MuJoCo found a NaN, an inf or a huge {_CHECKS[fired]}{where} "
        f"and {outcome}. Usual causes: a stiff actuator pressing a light object, a very large gain, force or mass "
        "ratio, or a long timestep. Call sim.reset() and retry with gentler values or a smaller "
        "Simulation(timestep=...)."
    )


def _where(model: mujoco.MjModel, fired: int, index: int) -> str:
    """Name the joint MuJoCo flagged: ``index`` is a ``qpos`` address for the position check, a dof for the others."""
    if fired == _QPOS:
        joint = int(np.searchsorted(model.jnt_qposadr, index, side="right")) - 1 if 0 <= index < model.nq else -1
    else:
        joint = int(model.dof_jntid[index]) if 0 <= index < model.nv else -1
    if joint < 0:
        return ""
    name, body = model.joint(joint).name, model.body(int(model.jnt_bodyid[joint])).name
    return f" at joint {name!r} of body {body!r}" if name else f" at body {body!r}"
