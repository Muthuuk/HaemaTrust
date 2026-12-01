"""Every guided scenario must take the route it promises evaluators."""
import pytest
from haematrust.tools import build_tools
from haematrust.agents import HaemaTrustOrchestrator
from haematrust.scenarios import SCENARIOS, build_case, describe


@pytest.fixture(scope="module")
def orch():
    return HaemaTrustOrchestrator(build_tools(verbose=False))


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_scenario_route_matches_expectation(orch, name):
    case, report, log = orch.run(build_case(name))
    assert case.status == SCENARIOS[name]["expected"]
    assert log.verify()
    assert all(isinstance(describe(e), str) for e in log.entries)


def test_full_journey_uses_every_clinical_agent(orch):
    case, _, log = orch.run(build_case("10. Full patient journey: all agents together"))
    actions = {e["action"] for e in log.entries}
    assert {"fbc_triage", "cell_identification", "lineage_call", "working_diagnosis",
            "draft_plan", "monitoring_plan", "route"} <= actions
