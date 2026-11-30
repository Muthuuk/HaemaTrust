"""Reproduce every number in the paper: model benchmarks, trust metrics,
three end-to-end agent cases, latency, audit-log integrity and ROI."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from haematrust import data, roi
from haematrust.models import FBCTriage
from haematrust.tools import build_tools
from haematrust.agents import Case, HaemaTrustOrchestrator
from haematrust.data import FBC_FEATURES

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)


def demo_cases(tools):
    fbc = data.load_fbc()
    ida = fbc[fbc.Diagnosis == "Iron deficiency anemia"].iloc[3][FBC_FEATURES].to_dict()
    Xtr, ytr, Xte, yte, genes = data.load_golub()
    aml_row = Xte[yte == "AML"].iloc[[0]]
    img_dir, boxes = data.load_bccd()
    from skimage.io import imread
    fn = boxes.filename.iloc[0]
    img = imread(img_dir / fn)
    crops = [img[b.ymin:b.ymax, b.xmin:b.xmax] for _, b in boxes[boxes.filename == fn].iterrows()]
    return [
        Case("C1-anaemia", fbc=ida, cell_crops=crops),
        Case("C2-AML-FLT3", expression=aml_row, aml={"male": 1, "flt3": "C"}),
        Case("C3-MGUS", mgus={"age": 72, "male": 0, "hgb": 11.8, "creat": 1.1, "mspike": 1.9}),
    ]


def main():
    t0 = time.time()
    tools = build_tools()
    res = {"fbc_benchmark": FBCTriage().benchmark(data.load_fbc()),
           "fbc_test": tools["fbc"].test_report, "morphology": tools["morph"].report,
           "genomics": tools["genomics"].report, "aml": tools["planner"].report,
           "mgus": tools["mgus"].report}
    orch = HaemaTrustOrchestrator(tools)
    res["cases"] = {}
    for c in demo_cases(tools):
        t = time.time()
        case, report, log = orch.run(c)
        res["cases"][c.case_id] = {"status": case.status, "seconds": round(time.time() - t, 2),
                                   "report": report, "audit_entries": len(log.entries),
                                   "audit_valid": log.verify()}
        if c.case_id == "C2-AML-FLT3":       # demonstrate tamper detection
            orch.sign_off(case, log, "Dr Example", "approve", "Agree with induction plan")
            ok_before = log.verify()
            log.entries[2]["payload"]["dx"] = ["edited after the fact"]
            res["audit_tamper_test"] = {"valid_before": ok_before, "valid_after_edit": log.verify()}
    res["roi"] = {"base": roi.evaluate(), "tornado": roi.tornado(), "monte_carlo": roi.monte_carlo()}
    res["runtime_seconds"] = round(time.time() - t0, 1)
    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=float))
    for k, v in res["cases"].items():
        print("=" * 70); print(v["report"])
    print("Done in", res["runtime_seconds"], "s")


if __name__ == "__main__":
    main()
