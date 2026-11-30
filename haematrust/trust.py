"""Trust controls shared by every agent (the 'V-EGRCS' layer).

* Validation  - calibration error and conformal prediction sets
* Ethics      - subgroup performance gaps (fairness)
* Governance  - tamper-evident audit log (SHA-256 hash chain)
* Risk        - out-of-distribution (OOD) detection and defer-to-human rules
* Compliance  - model cards record intended use, data and limits
* Security    - inputs are range-checked before they reach a model
"""
from __future__ import annotations
import hashlib, json, time
from dataclasses import dataclass, field, asdict
import numpy as np
from sklearn.ensemble import IsolationForest


# ---------------------------------------------------------------- Validation
def expected_calibration_error(y_true, proba, n_bins: int = 10) -> float:
    """ECE for multi-class output, using the top-class confidence."""
    proba = np.asarray(proba)
    conf = proba.max(1)
    pred = proba.argmax(1)
    correct = (pred == np.asarray(y_true)).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


class SplitConformal:
    """Split-conformal classifier: turns probabilities into prediction *sets*
    that contain the true class with probability >= 1 - alpha (on exchangeable data).
    A set with more than one label is a built-in signal to defer to a human."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.qhat = None

    def fit(self, proba_cal, y_cal):
        scores = 1.0 - np.asarray(proba_cal)[np.arange(len(y_cal)), np.asarray(y_cal)]
        n = len(scores)
        level = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
        self.qhat = float(np.quantile(scores, level, method="higher"))
        return self

    def predict_sets(self, proba):
        return [np.where(1.0 - p <= self.qhat)[0].tolist() for p in np.asarray(proba)]

    @staticmethod
    def coverage(sets, y):
        return float(np.mean([yi in s for s, yi in zip(sets, y)]))


# ---------------------------------------------------------------- Risk
class OODGuard:
    """Flags inputs that look unlike the training data (Isolation Forest)."""

    def __init__(self, contamination: float = 0.02, seed: int = 7):
        self.model = IsolationForest(contamination=contamination, random_state=seed)

    def fit(self, X):
        self.model.fit(X)
        return self

    def is_ood(self, X) -> np.ndarray:
        return self.model.predict(X) == -1


def population_stability_index(expected, actual, bins: int = 10) -> float:
    """PSI between a reference and a new sample. Rule of thumb:
    < 0.10 stable, 0.10-0.25 watch, > 0.25 significant drift."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    qs = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(qs) < 3:
        return 0.0
    e = np.histogram(expected, qs)[0] / len(expected)
    a = np.histogram(np.clip(actual, qs[0], qs[-1]), qs)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


# ---------------------------------------------------------------- Ethics
def subgroup_gap(metric_fn, y, pred, groups) -> dict:
    """Metric per subgroup plus the largest gap between subgroups."""
    out = {}
    for g in np.unique(groups):
        m = np.asarray(groups) == g
        out[str(g)] = float(metric_fn(np.asarray(y)[m], np.asarray(pred)[m]))
    out["max_gap"] = float(max(out.values()) - min(out.values()))
    return out


# ---------------------------------------------------------------- Security
FBC_LIMITS = {  # physiologically plausible limits; values outside are rejected
    "WBC": (0.1, 400), "HGB": (2, 25), "MCV": (40, 150), "PLT": (1, 2500),
    "RBC": (0.5, 9), "HCT": (5, 75), "MCH": (10, 50), "MCHC": (15, 45),
}


def validate_fbc_input(record: dict) -> list[str]:
    problems = []
    for k, (lo, hi) in FBC_LIMITS.items():
        v = record.get(k)
        if v is None:
            problems.append(f"{k} missing")
        elif not (lo <= float(v) <= hi):
            problems.append(f"{k}={v} outside plausible range {lo}-{hi}")
    return problems


# ---------------------------------------------------------------- Governance
@dataclass
class AuditLog:
    """Append-only log; each entry stores the hash of the previous one, so any
    later edit breaks the chain and is detected by verify()."""
    entries: list = field(default_factory=list)

    def add(self, actor: str, action: str, payload: dict) -> dict:
        prev = self.entries[-1]["hash"] if self.entries else "GENESIS"
        body = {"t": round(time.time(), 3), "actor": actor, "action": action,
                "payload": payload, "prev": prev}
        body["hash"] = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()
        self.entries.append(body)
        return body

    def verify(self) -> bool:
        prev = "GENESIS"
        for e in self.entries:
            check = {k: v for k, v in e.items() if k != "hash"}
            if e["prev"] != prev:
                return False
            h = hashlib.sha256(json.dumps(check, sort_keys=True, default=str).encode()).hexdigest()
            if h != e["hash"]:
                return False
            prev = e["hash"]
        return True
