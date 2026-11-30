"""Build (or load from cache) every tool the agents need."""
from __future__ import annotations
from pathlib import Path
import joblib
from . import data, models, outcomes

CACHE = Path(__file__).resolve().parent.parent / "artifacts" / "tools.joblib"


def build_tools(force: bool = False, verbose: bool = True) -> dict:
    if CACHE.exists() and not force:
        return joblib.load(CACHE)
    say = print if verbose else (lambda *a: None)
    say("Training FBC triage tool ...")
    fbc = models.FBCTriage().fit(data.load_fbc())
    say("Training morphology tool (about 3 minutes on CPU) ...")
    img_dir, boxes = data.load_bccd()
    morph = models.MorphologyTool().build(img_dir, boxes)
    morph.report = morph.fit_evaluate()
    say("Training genomic subtype tool ...")
    gen = models.GenomicSubtyper()
    gen.report = gen.fit_evaluate(*data.load_golub())
    say("Fitting AML treatment planner ...")
    planner = outcomes.TreatmentPlanner()
    planner.prepare(data.load_myeloid())
    planner.report = planner.fit_evaluate()
    say("Fitting MGUS monitor ...")
    mgus = outcomes.MGUSMonitor()
    mgus.prepare(data.load_mgus2())
    mgus.report = mgus.fit_evaluate()
    tools = {"fbc": fbc, "morph": morph, "genomics": gen, "planner": planner, "mgus": mgus}
    CACHE.parent.mkdir(exist_ok=True)
    joblib.dump(tools, CACHE)
    return tools
