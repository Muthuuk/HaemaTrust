"""Return-on-investment (ROI) model for introducing HaemaTrust into a hospital
haematology laboratory. All inputs are ASSUMPTIONS for a mid-sized NHS trust and
must be replaced with local figures before any business case is submitted."""
from __future__ import annotations
import numpy as np

BASE = dict(
    fbc_per_year=600_000,        # FBCs processed per year
    film_rate=0.12,              # share of FBCs that trigger a manual blood film
    film_minutes=8.0,            # biomedical scientist (BMS) minutes per film
    bms_cost_hour=32.0,          # GBP, Band 6 incl. on-costs
    film_time_saving=0.40,       # AI pre-classification cuts film time by this share
    films_avoided=0.15,          # triage avoids this share of films altogether
    mdt_cases=2_000,             # haematology MDT case discussions per year
    mdt_prep_minutes=30.0,       # consultant minutes to prepare one case
    consultant_cost_hour=110.0,  # GBP incl. on-costs
    mdt_saving=0.40,             # agent summary cuts preparation time by this share
    haematinic_requests=30_000,  # ferritin/B12/folate panels per year
    haematinic_cost=10.0,        # GBP per panel
    haematinic_avoided=0.05,     # inappropriate requests avoided by reflex rules
    setup_cost=150_000.0,        # year-0: integration, validation, DPIA, training
    annual_cost=100_000.0,       # licence/cloud 60k + governance 0.4 WTE 25k + revalidation 15k
    years=5, discount=0.035,     # HM Treasury Green Book discount rate
)


def annual_benefit(p: dict) -> dict:
    films = p["fbc_per_year"] * p["film_rate"]
    film_cost = p["film_minutes"] / 60 * p["bms_cost_hour"]
    avoided = films * p["films_avoided"] * film_cost
    faster = films * (1 - p["films_avoided"]) * film_cost * p["film_time_saving"]
    mdt = p["mdt_cases"] * p["mdt_prep_minutes"] / 60 * p["consultant_cost_hour"] * p["mdt_saving"]
    tests = p["haematinic_requests"] * p["haematinic_avoided"] * p["haematinic_cost"]
    hours = (films * p["films_avoided"] * p["film_minutes"] + films * (1 - p["films_avoided"]) * p["film_minutes"] * p["film_time_saving"]) / 60
    return {"films_avoided": avoided, "film_time": faster, "mdt_prep": mdt, "tests": tests,
            "total": avoided + faster + mdt + tests, "bms_hours_released": hours,
            "consultant_hours_released": p["mdt_cases"] * p["mdt_prep_minutes"] / 60 * p["mdt_saving"]}


def evaluate(p: dict | None = None) -> dict:
    p = {**BASE, **(p or {})}
    b = annual_benefit(p)
    flows = [-p["setup_cost"]] + [b["total"] - p["annual_cost"]] * p["years"]
    disc = [f / (1 + p["discount"]) ** t for t, f in enumerate(flows)]
    cum = np.cumsum(flows)
    payback = next((t for t, c in enumerate(cum) if c >= 0), None)
    cost = p["setup_cost"] + p["annual_cost"] * p["years"]
    return {"annual": b, "npv": float(sum(disc)), "roi": float((b["total"] * p["years"] - cost) / cost),
            "payback_year": payback, "cumulative": cum.tolist(), "flows": flows}


def tornado(swing: float = 0.3) -> list:
    base = evaluate()["npv"]
    keys = ["film_rate", "film_minutes", "film_time_saving", "films_avoided", "mdt_saving",
            "bms_cost_hour", "consultant_cost_hour", "setup_cost", "annual_cost"]
    out = []
    for k in keys:
        lo = evaluate({k: BASE[k] * (1 - swing)})["npv"]
        hi = evaluate({k: BASE[k] * (1 + swing)})["npv"]
        out.append((k, lo - base, hi - base))
    return sorted(out, key=lambda r: abs(r[2] - r[1]), reverse=True)


def monte_carlo(n: int = 5000, seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    npvs = []
    for _ in range(n):
        draw = {k: BASE[k] * rng.triangular(0.7, 1.0, 1.3) for k in
                ["film_rate", "film_minutes", "film_time_saving", "films_avoided", "mdt_saving", "setup_cost", "annual_cost"]}
        npvs.append(evaluate(draw)["npv"])
    npvs = np.array(npvs)
    return {"p_positive": float((npvs > 0).mean()), "p5": float(np.percentile(npvs, 5)),
            "p50": float(np.median(npvs)), "p95": float(np.percentile(npvs, 95))}
