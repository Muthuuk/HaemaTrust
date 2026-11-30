import numpy as np
from haematrust.trust import SplitConformal, AuditLog, population_stability_index, validate_fbc_input, expected_calibration_error


def test_conformal_coverage_close_to_target():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(4) * 0.5, size=4000)
    y = np.array([rng.choice(4, p=pi) for pi in p])
    cp = SplitConformal(0.1).fit(p[:2000], y[:2000])
    assert SplitConformal.coverage(cp.predict_sets(p[2000:]), y[2000:]) >= 0.87


def test_audit_chain_detects_tampering():
    log = AuditLog()
    for i in range(5):
        log.add("agent", "step", {"i": i})
    assert log.verify()
    log.entries[2]["payload"]["i"] = 99
    assert not log.verify()


def test_psi_flags_shift():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 5000)
    assert population_stability_index(a, rng.normal(0, 1, 5000)) < 0.1
    assert population_stability_index(a, rng.normal(1.5, 1, 5000)) > 0.25


def test_input_validation_rejects_implausible_values():
    rec = {"WBC": 7, "HGB": 80, "MCV": 90, "PLT": 250, "RBC": 4.5, "HCT": 40, "MCH": 30, "MCHC": 33}
    assert any("HGB" in p for p in validate_fbc_input(rec))


def test_ece_perfect_calibration_is_small():
    y = np.array([0, 1] * 500)
    p = np.zeros((1000, 2)); p[np.arange(1000), y] = 1.0
    assert expected_calibration_error(y, p) < 1e-9
