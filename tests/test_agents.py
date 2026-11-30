"""End-to-end checks of the agent pathway (uses the cached tools)."""
import pytest
from haematrust.tools import build_tools
from haematrust.agents import Case, HaemaTrustOrchestrator
from haematrust.data import load_fbc, FBC_FEATURES


@pytest.fixture(scope="module")
def orch():
    return HaemaTrustOrchestrator(build_tools(verbose=False))


def test_no_case_is_auto_approved(orch):
    rec = load_fbc().iloc[0][FBC_FEATURES].to_dict()
    case, report, log = orch.run(Case("t1", fbc=rec))
    assert case.status != "approved_by_clinician"
    assert "sign-off" in report


def test_invalid_input_is_blocked(orch):
    rec = load_fbc().iloc[0][FBC_FEATURES].to_dict(); rec["HGB"] = 99
    case, _, _ = orch.run(Case("t2", fbc=rec))
    assert case.status == "blocked_invalid_input"


def test_urgent_rule_overrides_model(orch):
    rec = load_fbc().iloc[0][FBC_FEATURES].to_dict(); rec["PLT"] = 12
    case, _, _ = orch.run(Case("t3", fbc=rec))
    assert case.status == "urgent_human_review"


def test_signoff_records_clinician(orch):
    case, _, log = orch.run(Case("t4", mgus={"age": 60, "male": 1, "hgb": 13, "creat": 1, "mspike": 0.5}))
    orch.sign_off(case, log, "Dr Test", "approve")
    assert case.status == "approved_by_clinician" and log.verify()
