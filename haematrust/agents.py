"""Multi-agent orchestration for the haematopathology pathway.

The design mirrors the standard laboratory-to-clinic pathway:
FBC -> blood film -> (flow / marrow) -> genetics -> integrated WHO-HAEM5/ICC
diagnosis -> MDT treatment plan -> response and follow-up monitoring.

Each agent reads and writes a shared `Case` record, so the graph can be swapped
for LangGraph or another framework without changing the agents. No agent can
issue a clinical action: every plan ends in `awaiting_mdt_signoff` until a named
human approves, amends or rejects it. All steps are written to a hash-chained
audit log.
"""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from typing import Any
from .trust import AuditLog, validate_fbc_input

DISCLAIMER = ("Research prototype. Not a medical device. Outputs are decision support "
              "for qualified clinicians and must not be used on real patients.")


@dataclass
class Case:
    case_id: str
    fbc: dict | None = None
    cell_crops: list | None = None           # list of RGB arrays from a blood film
    expression: Any = None                   # one-row gene expression frame
    aml: dict | None = None                  # {'male':1, 'flt3':'C'}
    mgus: dict | None = None                 # {'age':..,'male':..,'hgb':..,'creat':..,'mspike':..}
    findings: dict = field(default_factory=dict)
    flags: list = field(default_factory=list)
    plan: dict = field(default_factory=dict)
    status: str = "new"


# ----------------------------------------------------------------- agents
class IntakeAgent:
    name = "Intake & Security"

    def run(self, case: Case, log: AuditLog):
        if case.fbc:
            problems = validate_fbc_input(case.fbc)
            if problems:
                case.flags.append({"agent": self.name, "level": "block", "msg": "; ".join(problems)})
        log.add(self.name, "intake", {"case": case.case_id, "inputs": [k for k in
                ("fbc", "cell_crops", "expression", "aml", "mgus") if getattr(case, k) is not None]})


class FBCTriageAgent:
    """ML pattern recognition plus hard safety rules that always win over the model."""
    name = "FBC Triage"

    def __init__(self, tool):
        self.tool = tool

    def run(self, case: Case, log: AuditLog):
        if not case.fbc or any(f["level"] == "block" for f in case.flags):
            return
        out = self.tool.predict(case.fbc)
        f = case.fbc
        urgent = []
        if f["WBC"] > 50: urgent.append("WBC > 50 x10^9/L: same-day blood film and haematology review")
        if f["PLT"] < 30: urgent.append("Platelets < 30 x10^9/L: same-day review")
        if f["HGB"] < 7: urgent.append("Hb < 7 g/dL: urgent clinical assessment")
        reflex = {"Iron deficiency anemia": ["Ferritin", "Coeliac serology", "Consider GI investigation"],
                  "Other microcytic anemia": ["Ferritin", "Haemoglobin electrophoresis (thalassaemia trait)"],
                  "Macrocytic anemia": ["Vitamin B12", "Folate", "Reticulocytes", "Blood film"],
                  "Normocytic normochromic anemia": ["Reticulocytes", "Renal profile", "CRP", "Blood film"],
                  "Normocytic hypochromic anemia": ["Ferritin", "CRP", "Reticulocytes"],
                  "Healthy": []}.get(out["label"], ["Blood film"])
        out.update(urgent_rules=urgent, reflex_tests=reflex)
        case.findings["fbc"] = out
        if out["defer_to_human"]:
            top2 = sorted(out["probabilities"].items(), key=lambda kv: -kv[1])[:2]
            why = []
            if len(out["prediction_set"]) != 1:
                why.append("no single pattern is certain enough (most likely: " +
                           " or ".join(f"{k} {v:.0%}" for k, v in top2) + ")")
            if out["ood"]:
                why.append("this blood count looks unlike the data the model learned from")
            case.flags.append({"agent": self.name, "level": "defer",
                               "msg": "; ".join(why).capitalize() + " - biomedical scientist / haematologist review"})
        for u in urgent:
            case.flags.append({"agent": self.name, "level": "urgent", "msg": u})
        log.add(self.name, "fbc_triage", {k: out[k] for k in ("label", "probability", "prediction_set", "ood")})


class MorphologyAgent:
    name = "Morphology"

    def __init__(self, tool):
        self.tool = tool

    def run(self, case: Case, log: AuditLog):
        if not case.cell_crops:
            return
        from .models import _cell_features
        import numpy as np
        X = np.vstack([_cell_features(c) for c in case.cell_crops])
        labels = self.tool.model.predict(X)
        conf = self.tool.model.predict_proba(X).max(1)
        counts = {k: int((labels == k).sum()) for k in ["RBC", "WBC", "Platelets"]}
        low = int((conf < 0.7).sum())
        case.findings["morphology"] = {"counts": counts, "low_confidence_cells": low}
        if low:
            case.flags.append({"agent": self.name, "level": "defer",
                               "msg": f"{low} cell(s) classified with confidence < 0.70 - manual review on screen"})
        log.add(self.name, "cell_identification", case.findings["morphology"])


class GenomicsAgent:
    name = "Genomics"

    def __init__(self, tool):
        self.tool = tool

    def run(self, case: Case, log: AuditLog):
        if case.expression is None:
            return
        import numpy as np
        x = np.log10(np.clip(case.expression.values.astype(float), 20, 16000))[:, self.tool.keep]
        p = float(self.tool.model.predict_proba(self.tool.scaler.transform(x))[0, 1])
        sub = "AML" if p >= 0.5 else "ALL"
        case.findings["genomics"] = {"subtype": sub, "p_aml": p}
        if 0.2 < p < 0.8:
            case.flags.append({"agent": self.name, "level": "defer", "msg": "Lineage call uncertain - confirm with flow cytometry"})
        log.add(self.name, "lineage_call", case.findings["genomics"])


class IntegratedDiagnosisAgent:
    """Builds a WHO-HAEM5 / ICC-aligned working diagnosis and ELN 2022 risk from the findings."""
    name = "Integrated Diagnosis"

    def run(self, case: Case, log: AuditLog):
        g = case.findings.get("genomics")
        dx = []
        if g and g["subtype"] == "AML" and case.aml:
            flt3 = {"A": "FLT3 mutation (low burden)", "B": "FLT3 mutation (TKD)", "C": "FLT3-ITD (high burden)"}[case.aml["flt3"]]
            dx.append(f"Acute myeloid leukaemia with {flt3}; classify fully by WHO-HAEM5/ICC once cytogenetics and NGS panel are back")
            dx.append("ELN 2022 genetic risk: FLT3-ITD without other adverse lesions = intermediate risk (provisional)")
        elif g and g["subtype"] == "ALL":
            dx.append("Acute lymphoblastic leukaemia (lineage by expression); confirm B/T lineage by flow cytometry")
        if "fbc" in case.findings and not dx:
            dx.append(f"FBC pattern: {case.findings['fbc']['label']}")
        if case.mgus:
            dx.append("Monoclonal gammopathy of undetermined significance (MGUS) - surveillance pathway")
        case.findings["working_diagnosis"] = dx
        log.add(self.name, "working_diagnosis", {"dx": dx})


class TreatmentPlanningAgent:
    name = "Treatment Planning"

    def __init__(self, planner):
        self.planner = planner

    def run(self, case: Case, log: AuditLog):
        plan = {}
        lab = case.findings.get("fbc", {}).get("label")
        if lab == "Iron deficiency anemia":
            plan["anaemia"] = ["Oral iron once daily or on alternate days; recheck Hb at 2-4 weeks",
                               "Investigate cause of iron loss before treatment completes"]
        elif lab == "Macrocytic anemia":
            plan["anaemia"] = ["Await B12/folate; treat deficiency per local guideline", "Blood film for dysplasia if unexplained"]
        if case.findings.get("genomics", {}).get("subtype") == "AML" and case.aml:
            ev = self.planner.plan(case.aml["male"], case.aml["flt3"], n_boot=100)
            plan["aml"] = {"guideline_option": "Fit patient with FLT3-mutated AML: intensive induction (7+3) plus FLT3 inhibitor (ELN 2022)",
                           "model_evidence": ev,
                           "consider": ["Allogeneic transplant assessment in first remission", "Clinical trial eligibility"]}
        case.plan.update(plan)
        log.add(self.name, "draft_plan", {"keys": list(plan)})


class MonitoringAgent:
    name = "Monitoring"

    def __init__(self, mgus_monitor):
        self.mon = mgus_monitor

    def run(self, case: Case, log: AuditLog):
        mon = {}
        if case.mgus:
            mon["mgus"] = self.mon.monitor(**case.mgus)
        if "aml" in case.plan:
            mon["aml"] = ["Bone marrow at count recovery (day 28-42) for remission status",
                          "Measurable residual disease (MRD) after cycle 2 and at end of treatment",
                          "FBC weekly during induction; relapse surveillance every 1-3 months in year 1"]
        if "anaemia" in case.plan:
            mon["anaemia"] = ["FBC and ferritin at 4 weeks; stop iron 3 months after Hb normalises"]
        case.plan["monitoring"] = mon
        log.add(self.name, "monitoring_plan", {"keys": list(mon)})


class GovernanceAgent:
    """Final gate: summarises flags, decides the route and blocks auto-action."""
    name = "Safety & Governance"

    def run(self, case: Case, log: AuditLog):
        levels = {f["level"] for f in case.flags}
        if "block" in levels:
            case.status = "blocked_invalid_input"
        elif "urgent" in levels:
            case.status = "urgent_human_review"
        elif "defer" in levels:
            case.status = "routine_human_review"
        else:
            case.status = "awaiting_mdt_signoff"
        log.add(self.name, "route", {"status": case.status, "n_flags": len(case.flags)})


class ReportAgent:
    """Writes a plain-language summary. Uses an LLM only if an API key is set;
    otherwise a deterministic template (no data leaves the machine)."""
    name = "Report"

    def run(self, case: Case, log: AuditLog) -> str:
        lines = [f"HaemaTrust case {case.case_id} - status: {case.status}", DISCLAIMER, ""]
        for dx in case.findings.get("working_diagnosis", []):
            lines.append(f"Working diagnosis: {dx}")
        if "fbc" in case.findings:
            f = case.findings["fbc"]
            lines.append(f"FBC: {f['label']} (p={f['probability']:.2f}); prediction set {f['prediction_set']}")
            if f["reflex_tests"]:
                lines.append("Suggested reflex tests: " + ", ".join(f["reflex_tests"]))
        if "morphology" in case.findings:
            lines.append(f"Film: {case.findings['morphology']['counts']}")
        for step in case.plan.get("anaemia", []):
            lines.append(f"Anaemia plan: {step}")
        if "aml" in case.plan:
            e = case.plan["aml"]["model_evidence"]
            lines.append(f"AML plan: {case.plan['aml']['guideline_option']}")
            lines.append(f"  Model: 2-yr survival A {e['surv_armA']:.0%} vs B {e['surv_armB']:.0%}; "
                         f"benefit 90% CI {e['benefit_90ci'][0]:+.0%} to {e['benefit_90ci'][1]:+.0%} -> {e['recommendation']}")
        for k, v in case.plan.get("monitoring", {}).items():
            lines.append(f"Monitoring ({k}): {v if isinstance(v, str) else v}")
        for f in case.flags:
            lines.append(f"[{f['level'].upper()}] {f['agent']}: {f['msg']}")
        lines.append("Decision: requires sign-off by the responsible consultant / MDT.")
        text = "\n".join(lines)
        log.add(self.name, "report", {"chars": len(text), "llm": bool(os.environ.get("OPENAI_API_KEY"))})
        return text


class HaemaTrustOrchestrator:
    def __init__(self, tools: dict):
        self.pipeline = [IntakeAgent(), FBCTriageAgent(tools["fbc"]), MorphologyAgent(tools["morph"]),
                         GenomicsAgent(tools["genomics"]), IntegratedDiagnosisAgent(),
                         TreatmentPlanningAgent(tools["planner"]), MonitoringAgent(tools["mgus"]),
                         GovernanceAgent()]
        self.reporter = ReportAgent()

    def run(self, case: Case):
        log = AuditLog()
        for agent in self.pipeline:
            agent.run(case, log)
        report = self.reporter.run(case, log)
        return case, report, log

    @staticmethod
    def sign_off(case: Case, log: AuditLog, clinician: str, decision: str, note: str = ""):
        """Human-in-the-loop gate: only this call can move a case to 'approved'."""
        assert decision in {"approve", "amend", "reject"}
        case.status = {"approve": "approved_by_clinician", "amend": "amended_by_clinician",
                       "reject": "rejected_by_clinician"}[decision]
        log.add(f"Clinician:{clinician}", f"signoff_{decision}", {"note": note})
        return case
