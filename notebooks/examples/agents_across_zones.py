"""A team of agents moves a parcel across two zones. Each zone's agent holds only its own arm.

    python agents_across_zones.py      # Claude on Amazon Bedrock; STRANDS_MODEL_ID picks another model id

Needs ``strands-agents>=1.34`` (the first release with ``Agent.as_tool``) and MuJoCo:
``pip install 'strands-robots[tools,mujoco]'``.

Two SO-101 arms share one world. The west arm serves the stock pad and the dock, the east arm the dock and the etch
pad. A supervisor agent plans the job and gives each leg to a zone agent (``Agent.as_tool``). A zone agent gets its
own arm's ``robot.tool`` and its zone's parcel tools, nothing else, so it cannot move the other arm or carry the
parcel outside its zone. The parcel changes owner only at the dock: one zone offers it, the other accepts it. A
checker agent with read-only ``status`` says whether the job is done.

The arm moves through policies, one Python function per pad. When the arm arrives, the parcel is set down under the
gripper: a grasp assist, not a physical grasp. A move that does not run to its end (an e-stop, a fault) is refused,
and the parcel stays where it was. Strands can run one turn's tool calls at the same time, so every parcel tool
holds the floor's lock from its first check to its last state change.
"""

import json
import os
import threading

from strands import Agent, tool

from strands_robots import Policy, RequestRefused, Robot, Simulation

REACH = {"shoulder_lift": 0.7, "elbow_flex": -0.6, "wrist_flex": 1.3}
HOME = {"shoulder_pan": 0.0, "shoulder_lift": 0.0, "elbow_flex": 0.0, "wrist_flex": 0.0}
PADS = {"west": {"stock": 0.0, "dock": -1.57}, "east": {"dock": -1.57, "etch": 0.0}}  # pad -> shoulder_pan
OTHER = {"west": "east", "east": "west"}
ASK = "Move the parcel from stock to etch."
CHECK = "Is the parcel on etch and owned by east? Answer CONFIRMED or NOT CONFIRMED, then the status you read."


class Floor:
    """Where the parcel is, which zone owns it, and which zone it is offered to."""

    def __init__(self, sim: Simulation, arms: dict[str, Robot]) -> None:
        self.sim, self.arms = sim, arms
        self.at, self.owner, self.offered_to = "stock", "west", None
        self.lock = threading.RLock()  # one parcel operation at a time, from its first check to its last change

    def reach(self, zone: str, pad: str | None) -> bool:
        """Move the zone's arm to a pad (None: home). False if the run ended early (e-stop, fault, deadline)."""
        pose = HOME if pad is None else {**REACH, "shoulder_pan": PADS[zone][pad]}
        return self.arms[zone].run(Policy(lambda obs: pose), seconds=1.5).stopped_by == "seconds"

    def set_down(self, zone: str) -> None:
        x, y, _ = self.sim.pose(f"{zone}/gripper").position
        self.sim.set_pose("parcel", position=[float(x), float(y), 0.02])

    def status(self) -> dict:
        with self.lock:
            x, y, z = (round(float(v), 3) for v in self.sim.pose("parcel").position)
            return {"at": self.at, "owner": self.owner, "offered_to": self.offered_to, "position": [x, y, z]}


def zone_tools(floor: Floor, zone: str) -> list:
    """carry, offer and accept for one zone. Each refuses with a sentence the agent can act on."""
    pads = sorted(PADS[zone])

    @tool(name=f"{zone}_carry", description=f"Carry the parcel with the {zone} arm to one of the pads {pads}.")
    def carry(to: str) -> dict:
        with floor.lock:
            if floor.owner != zone:
                raise RequestRefused(
                    f"{zone} does not own the parcel ({floor.owner} does): accept it at the dock first"
                )
            if floor.offered_to:
                raise RequestRefused(f"the parcel is offered to {floor.offered_to}: it stays at the dock")
            if to not in PADS[zone]:
                raise RequestRefused(f"{to!r} is not a {zone} pad; {zone} reaches {pads}")
            if not (floor.reach(zone, floor.at) and floor.reach(zone, to)):
                raise RequestRefused(f"the {zone} arm stopped before it reached {to}: the parcel stays at {floor.at}")
            floor.set_down(zone)
            floor.at = to
            home = floor.reach(zone, None)
            return {**floor.status(), "arm_home": home}

    @tool(name=f"{zone}_offer", description=f"Offer the parcel at the dock to {OTHER[zone]}.")
    def offer() -> dict:
        with floor.lock:
            if floor.owner != zone or floor.at != "dock":
                raise RequestRefused(f"{zone} can offer only a parcel it owns at the dock: {floor.status()}")
            floor.offered_to = OTHER[zone]
            return floor.status()

    @tool(name=f"{zone}_accept", description=f"Accept the parcel that {OTHER[zone]} offered at the dock.")
    def accept() -> dict:
        with floor.lock:
            if floor.offered_to != zone or floor.at != "dock":
                raise RequestRefused(f"nothing is offered to {zone} at the dock: {floor.status()}")
            floor.owner, floor.offered_to = zone, None
            return floor.status()

    return [carry, offer, accept]


def trace(agent: Agent) -> list[tuple[str, str]]:
    """Every tool call of the agent's last conversation as (tool, status), in order."""
    calls, status = [], {}
    for message in agent.messages:
        for block in message["content"]:
            if "toolUse" in block:
                calls.append((block["toolUse"]["toolUseId"], block["toolUse"]["name"]))
            if "toolResult" in block:
                status[block["toolResult"]["toolUseId"]] = block["toolResult"]["status"]
    return [(name, status.get(tid, "-")) for tid, name in calls]


def main(models: dict | None = None) -> tuple[Simulation, Floor, dict[str, Agent]]:
    models = models or {}
    sim = Simulation()
    arms = {
        "west": Robot("so101", sim=sim, id="west", position=(-0.3, 0, 0)),
        "east": Robot("so101", sim=sim, id="east", position=(0.3, 0, 0), orientation=(0, 0, 0, 1)),
    }
    sim.add_object(name="parcel", shape="box", size=0.02, position=[0, 0, 0.02], color=[1, 0.4, 0.7, 1])
    floor = Floor(sim, arms)
    floor.reach("west", "stock")
    floor.set_down("west")
    floor.reach("west", None)

    @tool
    def status() -> dict:
        """Where the parcel is, which zone owns it and which zone it is offered to. Read-only."""
        return floor.status()

    def model(role: str):
        return models.get(role) or os.environ.get("STRANDS_MODEL_ID")

    agents = {
        zone: Agent(
            name=zone,
            model=model(zone),
            system_prompt=f"You run the {zone} arm. Its pads: {sorted(PADS[zone])}. Use your tools; report what "
            "you did and anything refused.",
            tools=[arms[zone].tool, *zone_tools(floor, zone), status],
            callback_handler=None,
        )
        for zone in ("west", "east")
    }
    agents["supervisor"] = Agent(
        name="supervisor",
        model=model("supervisor"),
        system_prompt="You run a floor with two zones. west reaches stock and dock, east reaches dock and etch. The "
        "parcel changes owner only at the dock: the giving zone carries it there and offers it, then the receiving "
        "zone accepts it and carries it on. Give each zone one instruction. You move no arm yourself.",
        tools=[
            agents[z].as_tool(name=f"{z}_zone", description=f"Instruct the {z} zone agent.") for z in ("west", "east")
        ]
        + [status],
        callback_handler=None,
    )
    agents["checker"] = Agent(name="checker", model=model("checker"), tools=[status], callback_handler=None)

    print(f"> {ASK}\n{agents['supervisor'](ASK)}\n")
    print(f"> {CHECK}\n{agents['checker'](CHECK)}\n")
    for role in ("supervisor", "west", "east", "checker"):
        for name, result in trace(agents[role]):
            print(f"  {role}: {name}: {result}")
    print(json.dumps(floor.status()))
    return sim, floor, agents


if __name__ == "__main__":
    main()
