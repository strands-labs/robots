"""notebooks/examples/agents_across_zones.py runs end to end with one scripted model per agent: the supervisor gives
each leg to a zone agent, each zone agent holds only its own arm, the parcel changes owner only at the dock, and the
checker reads the result."""

from __future__ import annotations

import dataclasses
import importlib.util
import threading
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


def _zone(ex, floor, zone):
    return {t.tool_name.split("_", 1)[1]: t for t in ex.zone_tools(floor, zone)}


def test_a_move_cut_short_by_an_estop_is_refused_and_the_parcel_stays():
    ex = _example()
    sim, floor, _ = ex.main(_models())
    floor.owner, floor.at, floor.offered_to = "west", "stock", None
    sim.set_pose("parcel", position=[-0.3, 0.3, 0.02])
    arm = floor.arms["west"]
    run = arm.run
    arm.run = lambda *a, **k: dataclasses.replace(run(*a, **k), stopped_by="estop")
    with pytest.raises(
        ex.RequestRefused, match="the west arm stopped before it reached dock: the parcel stays at stock"
    ):
        _zone(ex, floor, "west")["carry"]("dock")
    assert (floor.at, floor.owner, floor.offered_to) == ("stock", "west", None)
    with pytest.raises(ex.RequestRefused, match="can offer only a parcel it owns at the dock"):
        _zone(ex, floor, "west")["offer"]()
    sim.close()


def test_an_offer_waits_until_a_carry_in_flight_has_finished():
    ex = _example()
    sim, floor, _ = ex.main(_models())
    floor.owner, floor.at, floor.offered_to = "west", "dock", None
    west = _zone(ex, floor, "west")
    arm = floor.arms["west"]
    run, offered, results = arm.run, [], {}

    def run_and_offer(*a, **k):
        if not offered:  # first move of the carry: try an offer from another thread while the carry holds the floor
            worker = threading.Thread(target=lambda: results.update(offer=_try(west["offer"])))
            offered.append(worker)
            worker.start()
            worker.join(0.5)
            results["blocked"] = worker.is_alive()
        return run(*a, **k)

    arm.run = run_and_offer
    west["carry"]("stock")
    offered[0].join(5)
    assert results["blocked"] is True
    # the offer saw the parcel back at stock, so it was refused instead of offering a parcel that left the dock
    assert isinstance(results["offer"], ex.RequestRefused)
    assert (floor.at, floor.offered_to) == ("stock", None)
    sim.close()


def _try(fn):
    try:
        return fn()
    except Exception as e:
        return e
