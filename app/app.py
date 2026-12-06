"""HaemaTrust web demo (Gradio). Run:  python app/app.py
Opens on a consent page; the tool UI only appears after the visitor accepts
that this is a research tool, not for use on real patients.

Version 1.1 adds what evaluators asked for: a "Start here" guide, ten guided
scenarios with expected-versus-actual results, a plain-language step-by-step
view of what each agent did, readable model evidence, a tamper test for the
audit log, and a feedback form.

Version 1.2 adds raised jump buttons (top bar and Start page), a Datasets tab
(source, size, link, why chosen, where used, limits), the dataset behind every
scenario, help text under every input box and hover/tap tips on result terms."""
from __future__ import annotations
import os, sys
import pathlib
from pathlib import Path
import gradio as gr
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from haematrust.tools import build_tools
from haematrust.agents import Case, HaemaTrustOrchestrator, DISCLAIMER
from haematrust.data import FBC_FEATURES
from haematrust.scenarios import SCENARIOS, build_case, describe, STEP_TEXT, film_crops
from haematrust import roi
from haematrust.guide import INPUT_HELP, GLOSSARY, add_tips, tip, datasets_md, data_behind, glossary_md, tour_embed, TOUR_VIDEO_ID, WHY_AGENTS_VIDEO_ID

TOOLS = build_tools()
ORCH = HaemaTrustOrchestrator(TOOLS)
STATE = {}
CSS = """
/* guided-tour video: responsive 16:9 player, kept to a comfortable width */
.tour {max-width: 760px; margin: 0 auto;} .tour-frame {position: relative; padding-top: 56.25%;}
.tour-frame iframe {position: absolute; inset: 0; width: 100%; height: 100%; border: 0; border-radius: 10px;}
.tour-link {text-align: center; font-size: 15px !important;}
body, .gradio-container {font-size: 18px !important;} h1 {font-size: 30px !important;}
button {font-size: 18px !important;} .look {background:#DDF1EF; padding:12px; border-radius:8px;}
/* raised "3D" jump buttons: a darker bottom edge and shadow that press down on click */
.jump button, button.jump {background: linear-gradient(#ffffff, #e8f3f2) !important; color: #0b4f4a !important;
  border: 1px solid #9cc9c4 !important; border-bottom: 5px solid #2a7f77 !important; border-radius: 12px !important;
  box-shadow: 0 4px 8px rgba(0,0,0,.18) !important; font-weight: 600 !important; transition: transform .08s, box-shadow .08s;}
button.jump:hover {transform: translateY(-2px); box-shadow: 0 7px 12px rgba(0,0,0,.22) !important;}
button.jump:active {transform: translateY(3px); border-bottom-width: 2px !important; box-shadow: 0 1px 2px rgba(0,0,0,.2) !important;}
button.card {min-height: 110px !important; white-space: pre-line !important; text-align: left !important; font-size: 17px !important;}
button.go3d {background: linear-gradient(#ff9a4d, #f36f12) !important; color: #fff !important; border-bottom: 5px solid #b24c05 !important;}
/* hover (desktop) or tap (phone) tips on result words */
.tip {border-bottom: 2px dotted #2a7f77; cursor: help; position: relative; white-space: nowrap;}
.tip::after {content: "i"; display: inline-block; margin-left: 3px; width: 1.1em; height: 1.1em; line-height: 1.1em; text-align: center; border-radius: 50%; background: #2a7f77; color: #fff; font-size: 70%; font-weight: bold; font-style: normal;}
.tipbox {display: none; position: absolute; left: 0; top: 1.6em; z-index: 50; width: 280px; white-space: normal;
  background: #0b4f4a; color: #fff; padding: 8px 10px; border-radius: 8px; font-size: 15px; font-weight: normal;
  box-shadow: 0 4px 10px rgba(0,0,0,.25);}
.tip:hover .tipbox, .tip:focus .tipbox {display: block;}
"""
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
    head += "\n\n*Hover over (or tap) a dotted word to see what it means.*"
    return add_tips(head), report, _steps_table(log)


# ------------------------------------------------------------------ callbacks
def scenario_info(name):
    sc = SCENARIOS[name]
    return (f"**The case:** {sc['what']}\n\n**What it demonstrates:** {sc['shows']}\n\n"
            f"<div class='look'><b>What to look for:</b> {sc['look']}</div>\n\n"
            f"**Data behind this case:** {data_behind([k for k in ('fbc', 'film', 'aml', 'mgus') if sc.get(k)])}")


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


# Shared clinician feedback form for all five AI agent apps; this link pre-selects "HaemaTrust" in question 1.
FEEDBACK_FORM_URL = ("https://forms.cloud.microsoft/Pages/ResponsePage.aspx?id=avQQIp-I0UecSYeCHmv1UQ3bz4pAts1IrL2vItohW7FUM1FKN0JERjNON0lPSEpMWU5CSFVDSzY1VS4u"
                     "&r2f3eb0c5080a474b989b28d08591d169=%22HaemaTrust%22")


# Anonymous usage counting with GoatCounter (goatcounter.com): page visits and button clicks for each app,
# with no cookies and no personal data. Visits are counted as "<app>/home" and clicks as "<app>/click/<button label>".
GOATCOUNTER_URL = "https://muthu-ai-apps.goatcounter.com/count"


def usage_head(app_key: str) -> str:
    """Script tags for the page <head> that count visits and button clicks for this app."""
    return ("<script>window.goatcounter={path:function(p){return '" + app_key + "'+(p==='/'?'/home':p);}};"
            "document.addEventListener('click',function(e){var b=e.target.closest&&e.target.closest('button,a');"
            "if(!b||!window.goatcounter||!window.goatcounter.count)return;"
            "var t=(b.innerText||b.getAttribute('aria-label')||'').replace(/\\s+/g,' ').trim().slice(0,60);"
            "if(t)window.goatcounter.count({path:'" + app_key + "/click/'+t,title:t,event:true});});</script>"
            '<script data-goatcounter="' + GOATCOUNTER_URL + '" async src="https://gc.zgo.at/count.js"></script>')


def usage_blocks_kw(app_key: str) -> dict:
    """Gradio 4 and 5 take extra <head> tags in gr.Blocks(); Gradio 6 takes them in launch() (see usage_launch_patch)."""
    import inspect
    return {"head": usage_head(app_key)} if "head" in inspect.signature(gr.Blocks.__init__).parameters else {}


def usage_launch_patch(demo, app_key: str) -> None:
    """On Gradio 6, add the counting tags to every demo.launch() call, wherever the app is launched from."""
    import inspect
    if "head" not in inspect.signature(gr.Blocks.launch).parameters:
        return
    original = demo.launch

    def launch(*args, **kwargs):
        kwargs["head"] = (kwargs.get("head") or "") + usage_head(app_key)
        return original(*args, **kwargs)
    demo.launch = launch


# ---------------------------------------------------------------------------
# My blood test results: a shared widget (bloodtests.js, next to this file) that reads a PDF or photo of a
# blood test report, or typed numbers, and explains each result in plain English. It runs entirely in the
# user's browser: the report is never uploaded to this server, saved or sent anywhere.
_BLOODTESTS_JS = pathlib.Path(__file__).with_name("bloodtests.js")


def bloodtest_head() -> str:
    """The widget's script for the page head (empty if the file is missing, so the app still starts)."""
    try:
        code = _BLOODTESTS_JS.read_text(encoding="utf-8")
    except OSError:
        return ""
    return "<script>" + code.replace("</script", "<\\/script") + "\nBloodTests.autoMount();</script>"


def bloodtest_panel(app_key: str):
    """Place the widget here; the script in the page head fills it in when it appears on screen."""
    return gr.HTML(f'<div class="bt-root" data-app="{app_key}" style="--bt-accent:#B03A2E"></div>')


_usage_head_counting = usage_head


def usage_head(app_key: str) -> str:  # noqa: F811 - the counting tags plus the blood test widget
    return _usage_head_counting(app_key) + bloodtest_head()


def feedback_text(role, useful, clear, best, missing, would_use):
    return (f"Subject: HaemaTrust evaluation feedback\n\nRole: {role}\nUsefulness (1-5): {useful}\nClarity (1-5): {clear}\n"
            f"Most useful feature: {best}\nWhat a real tool would need / what is missing: {missing}\n"
            f"Would you use a validated version in practice? {would_use}\n\n"
            f"Please copy this text and email it to {FEEDBACK_EMAIL}. Thank you.")


# ------------------------------------------------------------------ layout
START_MD = f"""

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

### How to evaluate it in 10 minutes (or use the buttons above)
1. Open **Guided scenarios**, pick a scenario, read *What to look for*, then press **Run scenario**.
2. Check the **Expected / Result** line, the safety flags and the **step-by-step** table.
3. Try at least scenarios **1, 2, 4, 5 and 10** (10 runs every agent on one patient).
4. Go to **Clinician sign-off**, approve or amend the case, then press **Tamper test**.
5. Optional: change the numbers yourself in **Try your own case**.
6. Tell us what you think: press **Give feedback** in the **Feedback** tab (a short anonymous Microsoft Form).

*AML cases take about 10-30 seconds because the planner recalculates its uncertainty 100 times.*

{DISCLAIMER}
"""

GR_MAJOR = int(gr.__version__.split(".")[0])
# Gradio 6 moved custom CSS from Blocks() to launch(); support both versions
BLOCKS_KW = {"title": "HaemaTrust"} if GR_MAJOR >= 6 else {"title": "HaemaTrust", "css": CSS}
FIRST = list(SCENARIOS)[0]

with gr.Blocks(**BLOCKS_KW, **usage_blocks_kw("haematrust")) as demo:
    usage_launch_patch(demo, "haematrust")
    consent = gr.Column(visible=True)
    tool = gr.Column(visible=False)
    with consent:
        gr.Markdown("# HaemaTrust: research demonstration\n" + DISCLAIMER +
                    "\n\nAll data are public research datasets. Do not enter real patient information. Anonymous visit counts and button clicks are collected to see how the app is used (no cookies, no personal data).")
        if TOUR_VIDEO_ID:
            # Guided tour first, so new users know what to expect before they start
            with gr.Accordion("▶ New here? Watch the 90-second guided tour", open=True):
                gr.HTML(tour_embed())
        if WHY_AGENTS_VIDEO_ID:
            with gr.Accordion("▶ Why AI agents? Benefits and safety, with Trust-Sentinel", open=False):
                gr.HTML(tour_embed(WHY_AGENTS_VIDEO_ID, "Why AI agents? Benefits and safety, with Trust-Sentinel"))
        agree = gr.Checkbox(label="I understand this is a research tool and will not use it on real patients")
        go = gr.Button("Continue", variant="primary")
    with tool:
        with gr.Row(elem_classes=["navbar"]):
            nav = {k: gr.Button(lbl, size="sm", min_width=90, elem_classes=["jump"]) for k, lbl in
                   [("start", "🏠 Start"), ("scen", "🧪 Scenarios"), ("own", "✏️ Own case"), ("sign", "✍️ Sign-off"),
                    ("evid", "📊 Evidence"), ("data", "🗂️ Datasets"), ("roi", "💷 ROI"), ("fb", "💬 Feedback")]}
        with gr.Tabs(selected="start") as tabs:
            with gr.Tab("1. Start here", id="start"):
                gr.Markdown("# HaemaTrust: trustworthy AI support for blood-disease diagnosis\n"
                            "**Press a button to jump straight to a feature**, or scroll down for the full guide. "
                            "The bar at the very top also jumps to any feature from any page.")
                if TOUR_VIDEO_ID:
                    with gr.Accordion("▶ Watch the 90-second guided tour", open=False):
                        gr.HTML(tour_embed())
                if WHY_AGENTS_VIDEO_ID:
                    with gr.Accordion("▶ Why AI agents? Benefits and safety, with Trust-Sentinel", open=False):
                        gr.HTML(tour_embed(WHY_AGENTS_VIDEO_ID, "Why AI agents? Benefits and safety, with Trust-Sentinel"))
                with gr.Row():
                    q_full = gr.Button("▶ Run the full patient journey\nEvery agent on one patient (scenario 10)",
                                       elem_classes=["jump", "card", "go3d"])
                    q_unsure = gr.Button("▶ See the AI say \"I'm not sure\"\nBorderline blood count (scenario 2)",
                                         elem_classes=["jump", "card", "go3d"])
                    q_safe = gr.Button("▶ See a safety rule beat the AI\nPlatelets of 12 (scenario 4)",
                                       elem_classes=["jump", "card", "go3d"])
                with gr.Row():
                    c_scen = gr.Button("🧪 Guided scenarios\n10 ready-made cases with expected results", elem_classes=["jump", "card"])
                    c_own = gr.Button("✏️ Try your own case\nChange the blood values yourself", elem_classes=["jump", "card"])
                    c_sign = gr.Button("✍️ Clinician sign-off\nApprove a draft and test tamper-proofing", elem_classes=["jump", "card"])
                with gr.Row():
                    c_evid = gr.Button("📊 Model evidence\nHow accurate each tool was", elem_classes=["jump", "card"])
                    c_data = gr.Button("🗂️ Datasets\nWhere the data came from and why", elem_classes=["jump", "card"])
                    c_roi = gr.Button("💷 ROI calculator\nSavings for a laboratory", elem_classes=["jump", "card"])
                gr.Markdown(START_MD)
            with gr.Tab("🩸 My blood tests", id="blood"):
                bloodtest_panel("haematrust")
            with gr.Tab("2. Guided scenarios", id="scen"):
                gr.Markdown("Pick a ready-made case. Each one shows a different capability and tells you what to look for.")
                sc_name = gr.Dropdown(list(SCENARIOS), value=FIRST, label="Scenario")
                sc_info = gr.Markdown(scenario_info(FIRST))
                sc_run = gr.Button("Run scenario", variant="primary")
                sc_out = gr.Markdown()
                sc_steps = gr.Dataframe(label="Step by step: what each agent did", wrap=True)
                sc_report = gr.Textbox(label="Draft report for the clinician", lines=14)
                with gr.Accordion("What do these words mean? (glossary)", open=False):
                    gr.Markdown(glossary_md())
                sc_name.change(scenario_info, sc_name, sc_info)
                sc_run.click(run_scenario, sc_name, [sc_out, sc_report, sc_steps])
            with gr.Tab("3. Try your own case", id="own"):
                gr.Markdown("Tick the parts of the pathway to include, change any values, then press **Run agents**. "
                            "Ticking everything runs the whole pathway on one patient.")
                with gr.Row():
                    use_fbc = gr.Checkbox(True, label="Blood count"); use_film = gr.Checkbox(False, label="Blood film image")
                    use_aml = gr.Checkbox(False, label="AML genetics + treatment"); use_mgus = gr.Checkbox(False, label="MGUS monitoring")
                with gr.Accordion("Blood count values (pre-filled with scenario 1)", open=True):
                    ex = SCENARIOS[FIRST]["fbc"]
                    with gr.Row():
                        fbc_inputs = [gr.Number(value=ex[f], label=f"{f} ({FBC_HELP[f]})", info=INPUT_HELP[f], min_width=160) for f in FBC_FEATURES]
                with gr.Row():
                    flt3 = gr.Dropdown(["A", "B", "C"], value="C", label="FLT3 mutation burden (A low, C high)", info=INPUT_HELP["flt3"])
                    sex = gr.Radio(["Female", "Male"], value="Male", label="Sex", info=INPUT_HELP["sex"])
                with gr.Row():
                    age = gr.Number(72, label="Age (MGUS)", info=INPUT_HELP["age"]); hgb = gr.Number(11.8, label="Haemoglobin g/dL (MGUS)", info=INPUT_HELP["mgus_hgb"])
                    creat = gr.Number(1.1, label="Creatinine mg/dL (MGUS)", info=INPUT_HELP["creat"]); mspike = gr.Number(1.9, label="M-spike g/dL (MGUS)", info=INPUT_HELP["mspike"])
                own_run = gr.Button("Run agents", variant="primary")
                own_out = gr.Markdown()
                own_steps = gr.Dataframe(label="Step by step: what each agent did", wrap=True)
                own_report = gr.Textbox(label="Draft report for the clinician", lines=14)
                with gr.Accordion("What do these words mean? (glossary)", open=False):
                    gr.Markdown(glossary_md())
                own_run.click(run_own, [use_fbc, use_film, use_aml, use_mgus, *fbc_inputs, flt3, sex, age, hgb, creat, mspike],
                              [own_out, own_report, own_steps])
            with gr.Tab("4. Clinician sign-off", id="sign"):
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
            with gr.Tab("5. Model evidence", id="evid"):
                gr.Markdown("How each tool performed on public test data (details in the ABH 2027 paper and on GitHub).")
                gr.Dataframe(evidence_table(), wrap=True)
                gr.Markdown("**What the scores mean** (hover or tap): " + ", ".join(
                    tip(t) for t in ("macro-F1", "C-index", "hazard ratio", "PSI", "drift", "confidence", "defer")) +
                    ". Each tool was tested on data it had never seen; the **Datasets** tab says where that data came from.")
            with gr.Tab("6. Datasets", id="data"):
                gr.Markdown(datasets_md())
            with gr.Tab("7. ROI calculator", id="roi"):
                gr.Markdown("Estimate the savings for a laboratory. All defaults are assumptions; change them to your own figures.")
                a = gr.Slider(0.05, 0.25, 0.12, label="Share of blood counts needing a manual film", info="E.g. 0.12 means 12 in every 100 blood counts need a person to look at a film.")
                b = gr.Slider(0.1, 0.7, 0.4, label="Time saved per film with AI pre-classification", info="E.g. 0.4 means each film review takes 40% less time.")
                c = gr.Number(150000, label="Set-up cost (£)"); d = gr.Number(100000, label="Annual running cost (£)")
                rb = gr.Button("Calculate", variant="primary"); ro = gr.Markdown()
                rb.click(roi_view, [a, b, c, d], ro)
            with gr.Tab("8. Feedback", id="fb"):
                gr.Markdown("Your view matters most on **usefulness** and **what a real tool would need**. "
                            "The short feedback form takes about 5-10 minutes, is anonymous and opens in a new tab "
                            "with HaemaTrust already selected. Please do not enter any patient information.")
                gr.Button("💬 Give feedback (Microsoft Form)", link=FEEDBACK_FORM_URL, variant="primary",
                          elem_classes=["jump", "go3d"])
                with gr.Accordion("Can't open Microsoft Forms? Prepare an email instead", open=False):
                    role = gr.Dropdown(["Haematologist", "Biomedical scientist", "GP", "Other clinician", "Researcher", "Other"], label="Your role")
                    useful = gr.Slider(1, 5, 3, step=1, label="How useful could this be? (1 not at all, 5 very)")
                    clear = gr.Slider(1, 5, 3, step=1, label="How clear was it to use? (1 confusing, 5 very clear)")
                    best = gr.Textbox(label="Most useful feature")
                    missing = gr.Textbox(label="What would a real tool need? What is missing?", lines=3)
                    would = gr.Radio(["Yes", "Maybe", "No"], label="Would you use a validated version in practice?")
                    fb = gr.Button("Prepare my feedback", variant="primary")
                    fb_out = gr.Textbox(label="Copy this and email it", lines=10)
                    fb.click(feedback_text, [role, useful, clear, best, missing, would], fb_out)
        # jump buttons: top bar and Start-page cards switch tabs; quick-start cards also load and run a scenario
        for k, b in nav.items():
            b.click(lambda k=k: gr.Tabs(selected=k), None, tabs)
        for b, k in [(c_scen, "scen"), (c_own, "own"), (c_sign, "sign"), (c_evid, "evid"), (c_data, "data"), (c_roi, "roi")]:
            b.click(lambda k=k: gr.Tabs(selected=k), None, tabs)
        for b, num in [(q_full, 10), (q_unsure, 2), (q_safe, 4)]:
            name = list(SCENARIOS)[num - 1]
            b.click(lambda name=name: (gr.Tabs(selected="scen"), name, scenario_info(name)), None,
                    [tabs, sc_name, sc_info]).then(run_scenario, sc_name, [sc_out, sc_report, sc_steps])
    go.click(lambda ok: (gr.update(visible=not ok), gr.update(visible=ok)), agree, [consent, tool])

if __name__ == "__main__":
    # On Render (or any host) bind to 0.0.0.0 and the PORT it provides; in Colab use --share
    launch_kw = {"share": "--share" in sys.argv, "server_name": "0.0.0.0",
                 "server_port": int(os.environ.get("PORT", 7860))}
    if GR_MAJOR >= 6:
        launch_kw["css"] = CSS
    demo.launch(**launch_kw)
