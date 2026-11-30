"""Treatment-planning and monitoring tools built on survival models.

TreatmentPlanner : AML trial data (FLT3-mutated). Estimates each patient's
                   survival under arm A and arm B and recommends an arm only when
                   the bootstrap interval for the benefit excludes zero;
                   otherwise it hands the decision to the MDT.
MGUSMonitor      : risk of progression to plasma-cell malignancy; maps risk to
                   an IMWG-style follow-up interval and checks for data drift.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from lifelines.statistics import logrank_test
from sklearn.model_selection import KFold
from .trust import population_stability_index, subgroup_gap

SEED = 42


def _cv_cindex(df, formula_cols, duration, event, k=5, penalizer=0.01):
    scores = []
    for tr, te in KFold(k, shuffle=True, random_state=SEED).split(df):
        cph = CoxPHFitter(penalizer=penalizer).fit(df.iloc[tr][formula_cols + [duration, event]], duration, event)
        risk = cph.predict_partial_hazard(df.iloc[te][formula_cols])
        scores.append(concordance_index(df.iloc[te][duration], -risk, df.iloc[te][event]))
    return float(np.mean(scores)), float(np.std(scores))


class TreatmentPlanner:
    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["armB"] = (d.trt == "B").astype(int)
        d["male"] = (d.sex == "m").astype(int)
        d["flt3_B"] = (d.flt3 == "B").astype(int)
        d["flt3_C"] = (d.flt3 == "C").astype(int)
        d["armB_x_flt3C"] = d.armB * d.flt3_C          # does benefit differ with mutation burden?
        d["years"] = d.futime / 365.25
        self.d = d
        return d

    def fit_evaluate(self) -> dict:
        d = self.d
        main = ["armB", "male", "flt3_B", "flt3_C"]
        self.cols = main + ["armB_x_flt3C"]
        self.cph = CoxPHFitter(penalizer=0.01).fit(d[self.cols + ["years", "death"]], "years", "death")
        s = self.cph.summary
        lr = logrank_test(d.years[d.armB == 1], d.years[d.armB == 0], d.death[d.armB == 1], d.death[d.armB == 0])
        c_mean, c_sd = _cv_cindex(d, self.cols, "years", "death")
        cr = d.groupby("trt").cr.mean().to_dict()
        rel = d[d.cr == 1].groupby("trt").relapse.mean().to_dict()
        return {"hr_armB": float(s.loc["armB", "exp(coef)"]),
                "hr_armB_ci": [float(s.loc["armB", "exp(coef) lower 95%"]), float(s.loc["armB", "exp(coef) upper 95%"])],
                "p_armB": float(s.loc["armB", "p"]),
                "hr_flt3C": float(s.loc["flt3_C", "exp(coef)"]), "p_flt3C": float(s.loc["flt3_C", "p"]),
                "p_interaction": float(s.loc["armB_x_flt3C", "p"]),
                "logrank_p": float(lr.p_value), "cv_cindex": c_mean, "cv_cindex_sd": c_sd,
                "cr_rate": {k: float(v) for k, v in cr.items()},
                "relapse_after_cr": {k: float(v) for k, v in rel.items()},
                "n": int(len(d)), "deaths": int(d.death.sum())}

    def plan(self, male: int, flt3: str, horizon_years: float = 2.0, n_boot: int = 200) -> dict:
        """Predicted survival at `horizon_years` under each arm, with bootstrap 90% interval."""
        def row(arm):
            r = {"armB": arm, "male": male, "flt3_B": int(flt3 == "B"), "flt3_C": int(flt3 == "C")}
            r["armB_x_flt3C"] = arm * r["flt3_C"]
            return pd.DataFrame([r])[self.cols]

        def surv(model, arm):
            return float(model.predict_survival_function(row(arm), times=[horizon_years]).iloc[0, 0])
        sA, sB = surv(self.cph, 0), surv(self.cph, 1)
        rng = np.random.default_rng(SEED)
        diffs = []
        for _ in range(n_boot):
            b = self.d.sample(len(self.d), replace=True, random_state=int(rng.integers(1e9)))
            m = CoxPHFitter(penalizer=0.01).fit(b[self.cols + ["years", "death"]], "years", "death")
            diffs.append(surv(m, 1) - surv(m, 0))
        lo, hi = np.percentile(diffs, [5, 95])
        if lo > 0:
            rec = "Arm B (standard chemotherapy + FLT3-targeted agent) favoured"
        elif hi < 0:
            rec = "Arm A favoured"
        else:
            rec = "No clear difference - refer to MDT for decision"
        return {"surv_armA": sA, "surv_armB": sB, "benefit": sB - sA,
                "benefit_90ci": [float(lo), float(hi)], "recommendation": rec, "horizon_years": horizon_years}


class MGUSMonitor:
    COLS = ["age", "male", "hgb", "creat", "mspike"]

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.dropna(subset=["hgb", "creat", "mspike"]).copy()
        d["male"] = (d.sex == "M").astype(int)
        d["pyears"] = d.ptime / 12.0
        self.d = d
        return d

    def fit_evaluate(self, split_year: int = 1985) -> dict:
        d = self.d
        c_mean, c_sd = _cv_cindex(d, self.COLS, "pyears", "pstat")
        self.cph = CoxPHFitter(penalizer=0.01).fit(d[self.COLS + ["pyears", "pstat"]], "pyears", "pstat")
        old, new = d[d.dxyr < split_year], d[d.dxyr >= split_year]
        temporal = CoxPHFitter(penalizer=0.01).fit(old[self.COLS + ["pyears", "pstat"]], "pyears", "pstat")
        c_temporal = concordance_index(new.pyears, -temporal.predict_partial_hazard(new[self.COLS]), new.pstat)
        psi = {c: population_stability_index(old[c], new[c]) for c in ["age", "hgb", "creat", "mspike"]}
        risk = self.cph.predict_partial_hazard(d[self.COLS])
        fair = subgroup_gap(lambda yt, r: concordance_index(d.loc[yt.index, "pyears"], -r, yt),
                            d.pstat, risk, d.sex.values) if False else self._fair(d, risk)
        s = self.cph.summary
        self.cut = np.quantile(risk, [0.5, 0.85])
        d["tier"] = np.where(risk >= self.cut[1], "High", np.where(risk >= self.cut[0], "Intermediate", "Low"))
        tiers = d.groupby("tier").pstat.mean().to_dict()
        return {"n": int(len(d)), "events": int(d.pstat.sum()), "cv_cindex": c_mean, "cv_cindex_sd": c_sd,
                "temporal_cindex": float(c_temporal), "n_old": int(len(old)), "n_new": int(len(new)),
                "psi": psi, "hr": {c: float(s.loc[c, "exp(coef)"]) for c in self.COLS},
                "p": {c: float(s.loc[c, "p"]) for c in self.COLS},
                "fairness_cindex_by_sex": fair, "progression_by_tier": {k: float(v) for k, v in tiers.items()}}

    def _fair(self, d, risk):
        out = {}
        for g in ["F", "M"]:
            m = (d.sex == g).values
            out[g] = float(concordance_index(d.pyears[m], -risk[m], d.pstat[m]))
        out["max_gap"] = abs(out["F"] - out["M"])
        return out

    def monitor(self, age, male, hgb, creat, mspike) -> dict:
        x = pd.DataFrame([dict(age=age, male=male, hgb=hgb, creat=creat, mspike=mspike)])[self.COLS]
        r = float(self.cph.predict_partial_hazard(x).iloc[0])
        s10 = float(self.cph.predict_survival_function(x, times=[10]).iloc[0, 0])
        tier = "High" if r >= self.cut[1] else "Intermediate" if r >= self.cut[0] else "Low"
        plan = {"Low": "Repeat serum protein electrophoresis at 6 months; if stable every 2-3 years",
                "Intermediate": "Review at 6 months, then annually for life",
                "High": "Review at 6 months, then annually; low threshold for haematology referral"}[tier]
        return {"risk_tier": tier, "progression_risk_10y": 1 - s10, "follow_up": plan}
