### Docs: an example where a team of agents moves a parcel across two zones

`notebooks/examples/agents_across_zones.py` puts two SO-101 arms in one world. A supervisor agent gives each leg of
the job to a zone agent through `Agent.as_tool()`, and each zone agent has only its own arm's `robot.tool` and its
zone's `carry`, `offer` and `accept` tools. The parcel changes owner only at the shared dock, and a checker agent
with a read-only `status` tool confirms the result. `tests/tools/test_agents_across_zones_example.py` runs it with
one scripted model per agent.
