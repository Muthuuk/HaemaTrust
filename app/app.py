"""HaemaTrust web demo (Gradio). Run:  python app/app.py
Opens on a consent page; the tool UI only appears after the visitor accepts
that this is a research tool, not for use on real patients."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import gradio as gr
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from haematrust.tools import build_tools
from haematrust.agents import Case, HaemaTrustOrchestrator, DISCLAIMER
from haematrust.data import FBC_FEATURES, load_fbc
from haematrust import roi

TOOLS = build_tools()
ORCH = HaemaTrustOrchestrator(TOOLS)
STATE = {}
CSS = "body, .gradio-container {font-size: 18px !important;} h1 {font-size: 30px !important;} button {font-size: 18px !important;}"
EXAMPLE = load_fbc().query("Diagnosis == 'Iron deficiency anemia'").iloc[3][FBC_FEATURES].to_dict()


def run_case(case_type, *vals):
    fbc = dict(zip(FBC_FEATURES, map(float, vals[:len(FBC_FEATURES)])))
    flt3, sex, age, hgb, creat, mspike = vals[len(FBC_FEATURES):]
    case = Case(f"demo-{case_type}")
    if case_type in ("FBC / anaemia", "All"):
        case.fbc = fbc
    if case_type in ("AML (FLT3)", "All"):
        from haematrust.data import load_golub
        Xtr, ytr, Xte, yte, _ = load_golub()
        case.expression = Xte[yte == "AML"].iloc[[0]]
        case.aml = {"male": int(sex == "Male"), "flt3": flt3}
    if case_type in ("MGUS surveillance", "All"):
        case.mgus = {"age": float(age), "male": int(sex == "Male"), "hgb": float(hgb),
                     "creat": float(creat), "mspike": float(mspike)}
    case, report, log = ORCH.run(case)
    STATE["case"], STATE["log"] = case, log
    trail = pd.DataFrame([{"step": i + 1, "agent": e["actor"], "action": e["action"], "hash": e["hash"][:12]}
                          for i, e in enumerate(log.entries)])
    return report, trail, f"Status: {case.status}"


def sign(clinician, decision, note):
    if "case" not in STATE:
        return "Run a case first."
    if not clinician.strip():
        return "Enter the name of the responsible clinician."
    ORCH.sign_off(STATE["case"], STATE["log"], clinician, decision, note)
    return f"{STATE['case'].status} by {clinician}. Audit chain valid: {STATE['log'].verify()}"


def roi_view(film_rate, saving, setup, annual):
    r = roi.evaluate({"film_rate": film_rate, "film_time_saving": saving, "setup_cost": setup, "annual_cost": annual})
    return (f"Annual benefit £{r['annual']['total']:,.0f} | 5-year NPV £{r['npv']:,.0f} | ROI {r['roi']:.0%} | "
            f"payback in year {r['payback_year']} | BMS hours released {r['annual']['bms_hours_released']:,.0f}/yr")


GR_MAJOR = int(gr.__version__.split(".")[0])
# Gradio 6 moved custom CSS from Blocks() to launch(); support both versions
BLOCKS_KW = {"title": "HaemaTrust"} if GR_MAJOR >= 6 else {"title": "HaemaTrust", "css": CSS}

with gr.Blocks(**BLOCKS_KW) as demo:
    consent = gr.Column(visible=True)
    tool = gr.Column(visible=False)
    with consent:
        gr.Markdown("# HaemaTrust: research demonstration\n" + DISCLAIMER +
                    "\n\nAll data are public research datasets. Do not enter real patient information.")
        agree = gr.Checkbox(label="I understand this is a research tool and will not use it on real patients")
        go = gr.Button("Continue", variant="primary")
    with tool:
        gr.Markdown("# HaemaTrust: trustworthy agentic AI for haematopathology")
        with gr.Tab("Run a case"):
            case_type = gr.Radio(["FBC / anaemia", "AML (FLT3)", "MGUS surveillance", "All"], value="All", label="Pathway")
            with gr.Accordion("Full blood count", open=True):
                fbc_inputs = [gr.Number(value=round(EXAMPLE[f], 2), label=f) for f in FBC_FEATURES]
            with gr.Row():
                flt3 = gr.Dropdown(["A", "B", "C"], value="C", label="FLT3 burden (AML)")
                sex = gr.Radio(["Female", "Male"], value="Male", label="Sex")
            with gr.Row():
                age = gr.Number(72, label="Age (MGUS)"); hgb = gr.Number(11.8, label="Hb g/dL (MGUS)")
                creat = gr.Number(1.1, label="Creatinine mg/dL"); mspike = gr.Number(1.9, label="M-spike g/dL")
            run = gr.Button("Run agents", variant="primary")
            status = gr.Markdown()
            report = gr.Textbox(label="Agent report (draft for clinician)", lines=16)
            trail = gr.Dataframe(label="Tamper-evident audit trail")
            run.click(run_case, [case_type, *fbc_inputs, flt3, sex, age, hgb, creat, mspike], [report, trail, status])
        with gr.Tab("Clinician sign-off"):
            who = gr.Textbox(label="Responsible clinician"); dec = gr.Radio(["approve", "amend", "reject"], value="approve")
            note = gr.Textbox(label="Note"); btn = gr.Button("Record decision"); out = gr.Markdown()
            btn.click(sign, [who, dec, note], out)
        with gr.Tab("Model evidence"):
            gr.JSON({k: TOOLS[k].report if hasattr(TOOLS[k], "report") else TOOLS[k].test_report for k in TOOLS})
        with gr.Tab("ROI calculator"):
            a = gr.Slider(0.05, 0.25, 0.12, label="Film review rate"); b = gr.Slider(0.1, 0.7, 0.4, label="Film time saving")
            c = gr.Number(150000, label="Set-up cost (£)"); d = gr.Number(100000, label="Annual running cost (£)")
            rb = gr.Button("Calculate"); ro = gr.Markdown()
            rb.click(roi_view, [a, b, c, d], ro)
    go.click(lambda ok: (gr.update(visible=not ok), gr.update(visible=ok)), agree, [consent, tool])

if __name__ == "__main__":
    # On Render (or any host) bind to 0.0.0.0 and the PORT it provides; in Colab use --share
    launch_kw = {"share": "--share" in sys.argv, "server_name": "0.0.0.0",
                 "server_port": int(os.environ.get("PORT", 7860))}
    if GR_MAJOR >= 6:
        launch_kw["css"] = CSS
    demo.launch(**launch_kw)
