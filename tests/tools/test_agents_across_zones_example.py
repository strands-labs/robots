"""notebooks/examples/agents_across_zones.py runs end to end with one scripted model per agent: the supervisor gives
each leg to a zone agent, each zone agent holds only its own arm, the parcel changes owner only at the dock, and the
checker reads the result."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from scripted_model import ScriptedModel

EXAMPLE = Path(__file__).resolve().parents[2] / "notebooks" / "examples" / "agents_across_zones.py"


def _example():
    spec = importlib.util.spec_from_file_location("agents_across_zones", EXAMPLE)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _models() -> dict[str, ScriptedModel]:
    return {
        "supervisor": ScriptedModel(
            [
                ("west_zone", {"input": "Carry the parcel from stock to the dock and offer it to east."}),
                ("east_zone", {"input": "Accept the parcel at the dock and carry it to etch."}),
            ]
        ),
        # west first tries to carry past its zone, is refused, then does its leg
        "west": ScriptedModel([("west_carry", {"to": "etch"}), ("west_carry", {"to": "dock"}), ("west_offer", {})]),
        # east first tries to carry before it owns the parcel, is refused, then accepts and carries
        "east": ScriptedModel([("east_carry", {"to": "etch"}), ("east_accept", {}), ("east_carry", {"to": "etch"})]),
        "checker": ScriptedModel([("status", {})]),
    }


def test_the_team_moves_the_parcel_from_stock_to_etch_through_the_dock(capsys):
    ex = _example()
    models = _models()
    sim, floor, agents = ex.main(models)
    assert ex.trace(agents["supervisor"]) == [("west_zone", "success"), ("east_zone", "success")]
    assert ex.trace(agents["west"]) == [("west_carry", "error"), ("west_carry", "success"), ("west_offer", "success")]
    assert ex.trace(agents["east"]) == [("east_carry", "error"), ("east_accept", "success"), ("east_carry", "success")]
    assert ex.trace(agents["checker"]) == [("status", "success")]
    assert (floor.at, floor.owner, floor.offered_to) == ("etch", "east", None)
    # the parcel sits on the floor in the east arm's etch corner, not at the dock
    x, y, z = sim.pose("parcel").position
    assert x > 0.2 and y > 0.2 and z == pytest.approx(0.02, abs=0.01)
    assert "west: west_carry: error" in capsys.readouterr().out
    sim.close()


def test_each_agent_is_given_only_its_own_arm():
    ex = _example()
    sim, _, agents = ex.main(_models())
    tools = {role: set(agent.tool_names) for role, agent in agents.items()}
    assert "robot_west" in tools["west"] and not any("east" in t for t in tools["west"])
    assert "robot_east" in tools["east"] and not any("west" in t for t in tools["east"])
    assert tools["supervisor"] == {"west_zone", "east_zone", "status"}
    assert tools["checker"] == {"status"}
    sim.close()


def test_the_refusals_say_what_to_do_next():
    ex = _example()
    models = _models()
    sim, _, agents = ex.main(models)
    results = [
        b["toolResult"]["content"][0]["text"]
        for role in ("west", "east")
        for m in agents[role].messages
        for b in m["content"]
        if "toolResult" in b and b["toolResult"]["status"] == "error"
    ]
    assert len(results) == 2
    assert "'etch' is not a west pad; west reaches ['dock', 'stock']" in results[0]
    assert "east does not own the parcel (west does): accept it at the dock first" in results[1]
    sim.close()
