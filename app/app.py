"""HaemaTrust web demo (Gradio). Run:  python app/app.py
Opens on a consent page; the tool UI only appears after the visitor accepts
that this is a research tool, not for use on real patients.

Version 1.1 adds what evaluators asked for: a "Start here" guide, ten guided
scenarios with expected-versus-actual results, a plain-language step-by-step
view of what each agent did, readable model evidence, a tamper test for the
audit log, and a feedback form."""
from __future__ import annotations
import os, sys
from pathlib import Path
import gradio as gr
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from haematrust.tools import build_tools
from haematrust.agents import Case, HaemaTrustOrchestrator, DISCLAIMER
from haematrust.data import FBC_FEATURES
from haematrust.scenarios import SCENARIOS, build_case, describe, STEP_TEXT, film_crops
from haematrust import roi

TOOLS = build_tools()
ORCH = HaemaTrustOrchestrator(TOOLS)
STATE = {}
CSS = ("body, .gradio-container {font-size: 18px !important;} h1 {font-size: 30px !important;} "
       "button {font-size: 18px !important;} .look {background:#DDF1EF; padding:12px; border-radius:8px;}")
FEEDBACK_EMAIL = "muthu.ramachandran@forti5.tech"
FBC_HELP = {"WBC": "white cells x10^9/L", "LYMp": "lymphocytes %", "NEUTp": "neutrophils %", "LYMn": "lymphocytes x10^9/L",
            "NEUTn": "neutrophils x10^9/L", "RBC": "red cells x10^12/L", "HGB": "haemoglobin g/dL", "HCT": "haematocrit %",
            "MCV": "red cell size fL", "MCH": "Hb per cell pg", "MCHC": "Hb concentration g/dL", "PLT": "platelets x10^9/L",
            "PDW": "platelet size spread", "PCT": "platelet volume %"}
STATUS_TEXT = {
    "awaiting_mdt_signoff": "Waiting for clinician / MDT sign-off (no safety concerns raised)",
    "routine_human_review": "Sent for routine human review (the AI was unsure or the input looked unusual)",
    "urgent_human_review": "Sent for URGENT human review (a hard safety rule was triggered)",
    "blocked_invalid_input": "BLOCKED: an input value is impossible, so no diagnosis was attempted",
}


# ------------------------------------------------------------------ helpers
def _steps_table(log):
    """Plain-language version of the audit trail: one row per agent step."""
    rows = []
    for i, e in enumerate(log.entries):
        rows.append({"Step": i + 1, "Agent": e["actor"],
                     "What it did": STEP_TEXT.get(e["action"], e["action"].replace("_", " ")),
                     "Result": describe(e), "Fingerprint": e["hash"][:10]})
    return pd.DataFrame(rows)


def _flags_md(case):
    if not case.flags:
        return "No flags raised."
    icon = {"block": "⛔ BLOCK", "urgent": "🚨 URGENT", "defer": "🟡 DEFER"}
    return "\n".join(f"- **{icon.get(f['level'], f['level'])}** ({f['agent']}): {f['msg']}" for f in case.flags)


def _finish(case, report, log, expected=None):
    STATE["case"], STATE["log"] = case, log
    head = f"### Route chosen: {STATUS_TEXT.get(case.status, case.status)}"
    if expected:
        ok = case.status == expected
        head += (f"\n\n**Expected:** {STATUS_TEXT[expected]}  \n**Result:** "
                 + ("✅ behaved as expected" if ok else "❌ did not match - please report this"))
    head += "\n\n#### Safety flags\n" + _flags_md(case)
    head += "\n\n*Next: open the **Clinician sign-off** tab to approve, amend or reject this draft.*"
    return head, report, _steps_table(log)


# ------------------------------------------------------------------ callbacks
def scenario_info(name):
    sc = SCENARIOS[name]
    return (f"**The case:** {sc['what']}\n\n**What it demonstrates:** {sc['shows']}\n\n"
            f"<div class='look'><b>What to look for:</b> {sc['look']}</div>")


def run_scenario(name):
    case, report, log = ORCH.run(build_case(name))
    return _finish(case, report, log, SCENARIOS[name]["expected"])


def run_own(use_fbc, use_film, use_aml, use_mgus, *vals):
    n = len(FBC_FEATURES)
    fbc = dict(zip(FBC_FEATURES, map(float, vals[:n])))
    flt3, sex, age, hgb, creat, mspike = vals[n:]
    if not any([use_fbc, use_film, use_aml, use_mgus]):
        return "Tick at least one part of the pathway to run.", "", pd.DataFrame()
    case = Case("your-case")
    if use_fbc:
        case.fbc = fbc
    if use_film:
        case.cell_crops = film_crops()
    if use_aml:
        from haematrust.data import load_golub
        _, _, Xte, yte, _ = load_golub()
        case.expression = Xte[yte == "AML"].iloc[[0]]
        case.aml = {"male": int(sex == "Male"), "flt3": flt3}
    if use_mgus:
        case.mgus = {"age": float(age), "male": int(sex == "Male"), "hgb": float(hgb),
                     "creat": float(creat), "mspike": float(mspike)}
    return _finish(*ORCH.run(case))


def sign(clinician, decision, note):
    if "case" not in STATE:
        return "Run a scenario or your own case first.", pd.DataFrame()
    if not clinician.strip():
        return "Enter the name of the responsible clinician.", _steps_table(STATE["log"])
    ORCH.sign_off(STATE["case"], STATE["log"], clinician, decision, note)
    msg = (f"**Decision recorded:** {STATE['case'].status.replace('_', ' ')} by {clinician}.  \n"
           f"**Audit chain intact:** {'✅ yes' if STATE['log'].verify() else '❌ no'}")
    return msg, _steps_table(STATE["log"])


def tamper():
    """Show what happens if someone edits the record after the fact."""
    if "log" not in STATE or len(STATE["log"].entries) < 3:
        return "Run a case first."
    import copy
    log = copy.deepcopy(STATE["log"])            # work on a copy so the real record stays valid
    before = log.verify()
    log.entries[2]["payload"]["edited"] = "changed after sign-off"
    after = log.verify()
    return (f"Audit check before the edit: {'✅ valid' if before else '❌ invalid'}  \n"
            f"After secretly editing step 3: {'✅ valid' if after else '❌ INVALID - tampering detected'}  \n\n"
            "Each step stores a fingerprint (hash) of the step before it, so any later change breaks the chain. "
            "Your real case record has not been changed.")


def roi_view(film_rate, saving, setup, annual):
    r = roi.evaluate({"film_rate": film_rate, "film_time_saving": saving, "setup_cost": setup, "annual_cost": annual})
    return (f"**Annual benefit:** £{r['annual']['total']:,.0f}  \n**5-year net present value:** £{r['npv']:,.0f}  \n"
            f"**Return on investment:** {r['roi']:.0%}  \n**Payback:** year {r['payback_year']}  \n"
            f"**Scientist time released:** {r['annual']['bms_hours_released']:,.0f} hours a year")


def evidence_table():
    f, m, g, a, mg = (TOOLS[k] for k in ("fbc", "morph", "genomics", "planner", "mgus"))
    rows = [
        ["FBC triage", "Anaemia pattern from 14 blood-count values", f"Macro-F1 {f.test_report['macro_f1']:.3f}; calibration error {f.test_report['ece']:.3f}",
         f"Hands {f.test_report['deferral_rate']:.0%} of cases to a human; no errors in the rest"],
        ["Morphology", "Red cell / white cell / platelet from film images", f"Accuracy {m.report['accuracy']:.3f} on unseen slides",
         "Cells under 70% confidence flagged for review"],
        ["Genomics", "AML vs ALL from gene expression", f"{g.report['n_test'] - g.report['errors']}/{g.report['n_test']} correct; {g.report['n_genes_used']} genes used",
         "Uncertain calls sent for flow cytometry"],
        ["Treatment planner", "2-year survival under arm A vs arm B (AML, FLT3)", f"Hazard ratio arm B {a.report['hr_armB']:.2f}; C-index {a.report['cv_cindex']:.2f}",
         "Recommends an arm only if the 90% interval excludes no difference"],
        ["MGUS monitor", "Risk of progression to myeloma", f"C-index {mg.report['cv_cindex']:.2f} (later patients {mg.report['temporal_cindex']:.2f})",
         f"Drift alarm on M-spike (PSI {mg.report['psi']['mspike']:.2f})"],
    ]
    return pd.DataFrame(rows, columns=["Tool", "What it predicts", "Tested performance", "Safety behaviour"])


def feedback_text(role, useful, clear, best, missing, would_use):
    return (f"Subject: HaemaTrust evaluation feedback\n\nRole: {role}\nUsefulness (1-5): {useful}\nClarity (1-5): {clear}\n"
            f"Most useful feature: {best}\nWhat a real tool would need / what is missing: {missing}\n"
            f"Would you use a validated version in practice? {would_use}\n\n"
            f"Please copy this text and email it to {FEEDBACK_EMAIL}. Thank you.")


# ------------------------------------------------------------------ layout
START_MD = f"""
# HaemaTrust: trustworthy AI support for blood-disease diagnosis

**What it is.** HaemaTrust is a research demonstration of a team of AI "agents" that follows the normal laboratory
pathway for blood disorders: **blood count → blood film → genetics → diagnosis → treatment plan → monitoring**.
Each agent does one job, explains its result, says how sure it is, and passes the case on.
**No decision is ever final until a named clinician signs it off.**

### What it can do
| Agent | What it does | Where you see it |
|---|---|---|
| Intake & Security | blocks impossible values (e.g. haemoglobin 99) | Scenario 5 |
| FBC Triage | recognises anaemia patterns; defers when unsure or the count is unusual | Scenarios 1, 2, 3 |
| Safety rules | dangerous results (e.g. platelets 12) always go to urgent review | Scenario 4 |
| Morphology | identifies and counts cells on a blood-film image | Scenario 6 |
| Genomics + Diagnosis | AML vs ALL from genes; WHO/ICC-style diagnosis and ELN 2022 risk | Scenario 7 |
| Treatment Planning | guideline option plus personal survival estimate with uncertainty | Scenario 7 |
| Monitoring | MGUS risk tier and follow-up interval; MRD schedule for AML | Scenarios 8, 9 |
| Governance | tamper-evident record of every step and every human decision | Sign-off tab |

### How to evaluate it in 10 minutes
1. Open **Guided scenarios**, pick a scenario, read *What to look for*, then press **Run scenario**.
2. Check the **Expected / Result** line, the safety flags and the **step-by-step** table.
3. Try at least scenarios **1, 2, 4, 5 and 10** (10 runs every agent on one patient).
4. Go to **Clinician sign-off**, approve or amend the case, then press **Tamper test**.
5. Optional: change the numbers yourself in **Try your own case**.
6. Tell us what you think in the **Feedback** tab.

*AML cases take about 10-30 seconds because the planner recalculates its uncertainty 100 times.*

{DISCLAIMER}
"""

GR_MAJOR = int(gr.__version__.split(".")[0])
# Gradio 6 moved custom CSS from Blocks() to launch(); support both versions
BLOCKS_KW = {"title": "HaemaTrust"} if GR_MAJOR >= 6 else {"title": "HaemaTrust", "css": CSS}
FIRST = list(SCENARIOS)[0]

with gr.Blocks(**BLOCKS_KW) as demo:
    consent = gr.Column(visible=True)
    tool = gr.Column(visible=False)
    with consent:
        gr.Markdown("# HaemaTrust: research demonstration\n" + DISCLAIMER +
                    "\n\nAll data are public research datasets. Do not enter real patient information.")
        agree = gr.Checkbox(label="I understand this is a research tool and will not use it on real patients")
        go = gr.Button("Continue", variant="primary")
    with tool:
        with gr.Tab("1. Start here"):
            gr.Markdown(START_MD)
        with gr.Tab("2. Guided scenarios"):
            gr.Markdown("Pick a ready-made case. Each one shows a different capability and tells you what to look for.")
            sc_name = gr.Dropdown(list(SCENARIOS), value=FIRST, label="Scenario")
            sc_info = gr.Markdown(scenario_info(FIRST))
            sc_run = gr.Button("Run scenario", variant="primary")
            sc_out = gr.Markdown()
            sc_steps = gr.Dataframe(label="Step by step: what each agent did", wrap=True)
            sc_report = gr.Textbox(label="Draft report for the clinician", lines=14)
            sc_name.change(scenario_info, sc_name, sc_info)
            sc_run.click(run_scenario, sc_name, [sc_out, sc_report, sc_steps])
        with gr.Tab("3. Try your own case"):
            gr.Markdown("Tick the parts of the pathway to include, change any values, then press **Run agents**. "
                        "Ticking everything runs the whole pathway on one patient.")
            with gr.Row():
                use_fbc = gr.Checkbox(True, label="Blood count"); use_film = gr.Checkbox(False, label="Blood film image")
                use_aml = gr.Checkbox(False, label="AML genetics + treatment"); use_mgus = gr.Checkbox(False, label="MGUS monitoring")
            with gr.Accordion("Blood count values (pre-filled with scenario 1)", open=True):
                ex = SCENARIOS[FIRST]["fbc"]
                with gr.Row():
                    fbc_inputs = [gr.Number(value=ex[f], label=f"{f} ({FBC_HELP[f]})", min_width=160) for f in FBC_FEATURES]
            with gr.Row():
                flt3 = gr.Dropdown(["A", "B", "C"], value="C", label="FLT3 mutation burden (A low, C high)")
                sex = gr.Radio(["Female", "Male"], value="Male", label="Sex")
            with gr.Row():
                age = gr.Number(72, label="Age (MGUS)"); hgb = gr.Number(11.8, label="Haemoglobin g/dL (MGUS)")
                creat = gr.Number(1.1, label="Creatinine mg/dL (MGUS)"); mspike = gr.Number(1.9, label="M-spike g/dL (MGUS)")
            own_run = gr.Button("Run agents", variant="primary")
            own_out = gr.Markdown()
            own_steps = gr.Dataframe(label="Step by step: what each agent did", wrap=True)
            own_report = gr.Textbox(label="Draft report for the clinician", lines=14)
            own_run.click(run_own, [use_fbc, use_film, use_aml, use_mgus, *fbc_inputs, flt3, sex, age, hgb, creat, mspike],
                          [own_out, own_report, own_steps])
        with gr.Tab("4. Clinician sign-off"):
            gr.Markdown("The AI only drafts. A named clinician must approve, amend or reject the most recent case. "
                        "Every decision is added to the tamper-evident record.")
            who = gr.Textbox(label="Responsible clinician"); dec = gr.Radio(["approve", "amend", "reject"], value="approve", label="Decision")
            note = gr.Textbox(label="Note (e.g. reason for amending)")
            btn = gr.Button("Record decision", variant="primary"); out = gr.Markdown()
            signed_steps = gr.Dataframe(label="Updated record", wrap=True)
            btn.click(sign, [who, dec, note], [out, signed_steps])
            gr.Markdown("#### Tamper test\nSee what happens if someone secretly edits the record afterwards.")
            tbtn = gr.Button("Run tamper test"); tout = gr.Markdown()
            tbtn.click(tamper, None, tout)
        with gr.Tab("5. Model evidence"):
            gr.Markdown("How each tool performed on public test data (details in the ABH 2027 paper and on GitHub).")
            gr.Dataframe(evidence_table(), wrap=True)
        with gr.Tab("6. ROI calculator"):
            gr.Markdown("Estimate the savings for a laboratory. All defaults are assumptions; change them to your own figures.")
            a = gr.Slider(0.05, 0.25, 0.12, label="Share of blood counts needing a manual film")
            b = gr.Slider(0.1, 0.7, 0.4, label="Time saved per film with AI pre-classification")
            c = gr.Number(150000, label="Set-up cost (£)"); d = gr.Number(100000, label="Annual running cost (£)")
            rb = gr.Button("Calculate", variant="primary"); ro = gr.Markdown()
            rb.click(roi_view, [a, b, c, d], ro)
        with gr.Tab("7. Feedback"):
            gr.Markdown("Your view matters most on **usefulness** and **what a real tool would need**.")
            role = gr.Dropdown(["Haematologist", "Biomedical scientist", "GP", "Other clinician", "Researcher", "Other"], label="Your role")
            useful = gr.Slider(1, 5, 3, step=1, label="How useful could this be? (1 not at all, 5 very)")
            clear = gr.Slider(1, 5, 3, step=1, label="How clear was it to use? (1 confusing, 5 very clear)")
            best = gr.Textbox(label="Most useful feature")
            missing = gr.Textbox(label="What would a real tool need? What is missing?", lines=3)
            would = gr.Radio(["Yes", "Maybe", "No"], label="Would you use a validated version in practice?")
            fb = gr.Button("Prepare my feedback", variant="primary")
            fb_out = gr.Textbox(label="Copy this and email it", lines=10)
            fb.click(feedback_text, [role, useful, clear, best, missing, would], fb_out)
    go.click(lambda ok: (gr.update(visible=not ok), gr.update(visible=ok)), agree, [consent, tool])

if __name__ == "__main__":
    # On Render (or any host) bind to 0.0.0.0 and the PORT it provides; in Colab use --share
    launch_kw = {"share": "--share" in sys.argv, "server_name": "0.0.0.0",
                 "server_port": int(os.environ.get("PORT", 7860))}
    if GR_MAJOR >= 6:
        launch_kw["css"] = CSS
    demo.launch(**launch_kw)
