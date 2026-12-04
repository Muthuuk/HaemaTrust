"""Plain-language help content for the HaemaTrust app (added in v1.2).

Three things live here so the app and the tests share one source of truth:
  DATASETS   - where each public dataset comes from, its size, a link, why it
               was chosen, which feature uses it and what it cannot do.
  GLOSSARY   - short explanations of terms that appear in results, shown as
               hover (desktop) or tap (phone) tips.
  INPUT_HELP - one-line explanations of every input box, with typical adult
               ranges, shown under each box.
Ranges are approximate adult reference ranges for orientation only; local
laboratory ranges differ.
"""
from __future__ import annotations
import html
import re

DATASETS = {
    "fbc": dict(
        name="Anaemia-type blood count (CBC) dataset",
        source="Kaggle, mirrored on GitHub by F. Altuntabak",
        link="https://github.com/furkanaltuntabak/Anemia-Types-Classification",
        size="1,105 blood counts (after removing 45 duplicates); 14 values each; 6 anaemia patterns",
        why="The only open blood-count dataset we found with labelled anaemia types and all the usual analyser values, "
            "so it matches the first step of the real pathway.",
        used_in="FBC Triage agent; Guided scenarios 1-6 and 10; the blood-count boxes in Try your own case",
        limits="Labels may have been made by rules applied to the numbers, which makes the task easier than real life. "
               "No age, sex or clinical history.",
    ),
    "bccd": dict(
        name="BCCD blood-smear image dataset",
        source="Shenggan (2017), GitHub, MIT licence",
        link="https://github.com/Shenggan/BCCD_Dataset",
        size="364 microscope images with 1,780 marked cells (red cells, white cells, platelets)",
        why="Small, openly licensed and already marked up by hand, so the film tool can be trained and tested on an "
            "ordinary laptop or free Colab.",
        used_in="Morphology agent; Guided scenarios 6 and 10; the Blood film option in Try your own case",
        limits="Only three broad cell types. Real film review must also spot blasts, abnormal shapes and dysplasia.",
    ),
    "golub": dict(
        name="Golub leukaemia gene-expression data",
        source="Golub et al. (1999), Science; copy on GitHub",
        link="https://github.com/IsuruGunarathne/AML-ALL-Classifier",
        size="72 patients (38 for training, 34 kept apart for testing); 7,129 genes; AML vs ALL",
        why="The classic public benchmark for telling two acute leukaemias apart from genes, with a ready-made "
            "independent test set.",
        used_in="Genomics agent; Guided scenarios 7 and 10; the AML option in Try your own case",
        limits="Very few patients for so many genes; old microarray technology rather than modern sequencing.",
    ),
    "myeloid": dict(
        name="AML treatment trial data (R survival::myeloid)",
        source="R 'survival' package (Therneau); subset of the RATIFY trial",
        link="https://vincentarelbundock.github.io/Rdatasets/doc/survival/myeloid.html",
        size="646 patients with a FLT3 mutation; two treatment arms; survival, remission and relapse times",
        why="Open trial data that lets the planner compare two treatments for the same kind of patient.",
        used_in="Treatment Planning agent; Guided scenarios 7 and 10; the AML option in Try your own case",
        limits="Times were deliberately scrambled by the package authors to protect patients, so results show the "
               "method, not real treatment advice.",
    ),
    "mgus2": dict(
        name="MGUS follow-up data (R survival::mgus2)",
        source="R 'survival' package; Mayo Clinic study (Kyle et al., 2002)",
        link="https://vincentarelbundock.github.io/Rdatasets/doc/survival/mgus2.html",
        size="1,338 patients with complete records, followed for up to 35 years",
        why="Long real follow-up of a common pre-cancer condition, ideal for testing monitoring and data drift.",
        used_in="Monitoring agent; Guided scenarios 8 and 9; the MGUS option in Try your own case",
        limits="One US centre, patients diagnosed 1956-1994; modern care and tests differ.",
    ),
}

# which datasets sit behind each part of a case
PART_DATA = {"fbc": ["fbc"], "film": ["bccd"], "aml": ["golub", "myeloid"], "mgus": ["mgus2"]}

GLOSSARY = {
    "prediction set": "The list of answers the AI cannot rule out. One answer means it is confident; two or more means it is unsure and a person should look.",
    "confidence": "How sure the model is, from 0% to 100%. It has been checked (calibrated) so 90% really means right about 9 times in 10.",
    "defer": "The AI hands the case to a person instead of guessing, and says why.",
    "unusual input": "The case looks unlike the records the AI learned from, so its answer may not be reliable.",
    "urgent": "A hard safety rule fired (for example very low platelets). These always go to a person quickly, whatever the AI thinks.",
    "blocked": "A value is impossible (for example haemoglobin 99 g/dL), so no diagnosis was attempted. Usually a typing error.",
    "sign-off": "A named clinician approves, amends or rejects the draft. Nothing is final without this.",
    "fingerprint": "A code calculated from each step and the one before it. If anyone edits the record later, the codes stop matching and the tamper is caught.",
    "MDT": "Multidisciplinary team: the group of specialists who agree a diagnosis and plan together.",
    "AML": "Acute myeloid leukaemia, a fast-growing blood cancer.",
    "ALL": "Acute lymphoblastic leukaemia, another fast-growing blood cancer that needs different treatment from AML.",
    "FLT3": "A gene that is often changed in AML; patients with a high FLT3 burden (group C) usually do worse.",
    "MGUS": "A common, usually harmless condition in which plasma cells make an abnormal protein; a few patients go on to develop myeloma.",
    "M-spike": "The amount of abnormal protein in MGUS; a bigger M-spike means higher risk.",
    "MRD": "Measurable residual disease: the few cancer cells left after treatment, checked to spot relapse early.",
    "ELN 2022": "European LeukemiaNet 2022 guideline that groups AML into favourable, intermediate and adverse risk.",
    "hazard ratio": "Compares how fast bad events happen on two treatments. Below 1 means the second treatment does better.",
    "C-index": "How well a model ranks who gets worse first: 0.5 is a coin toss, 1.0 is perfect.",
    "macro-F1": "An accuracy score that counts rare and common diagnoses equally, from 0 to 1.",
    "drift": "The kind of patients or test machines has changed since the AI was trained, so it needs checking.",
    "PSI": "Population stability index, a drift alarm: under 0.1 is stable, over 0.25 is a big change.",
    "reflex tests": "Follow-up tests suggested automatically from the result, such as ferritin for iron deficiency.",
}

INPUT_HELP = {
    "WBC": "White blood cells, the infection fighters. Typical 4-11 x10^9/L; high in infection or leukaemia.",
    "LYMp": "Lymphocytes as a % of white cells. Typical 20-40%.",
    "NEUTp": "Neutrophils as a % of white cells. Typical 40-75%.",
    "LYMn": "Lymphocyte count. Typical 1.0-4.0 x10^9/L.",
    "NEUTn": "Neutrophil count. Typical 2.0-7.5 x10^9/L; low counts raise infection risk.",
    "RBC": "Red blood cells, which carry oxygen. Typical 4.0-5.8 x10^12/L.",
    "HGB": "Haemoglobin, the oxygen-carrying protein. Typical 12-17 g/dL; low means anaemia. Values over 25 are impossible.",
    "HCT": "Haematocrit: % of blood made of red cells. Typical 36-50%.",
    "MCV": "Average red cell size. Typical 80-100 fL; small (low) suggests iron deficiency, large (high) suggests B12/folate lack.",
    "MCH": "Haemoglobin per red cell. Typical 27-33 pg; low in iron deficiency.",
    "MCHC": "Haemoglobin concentration inside red cells. Typical 32-36 g/dL.",
    "PLT": "Platelets, which help blood clot. Typical 150-400 x10^9/L; below 30 triggers an urgent safety rule.",
    "PDW": "Spread of platelet sizes. Typical 10-18.",
    "PCT": "Share of blood volume made of platelets. Typical 0.2-0.4%.",
    "flt3": "How much of the FLT3 gene change the leukaemia carries: A low, B middle, C high (worse outlook).",
    "sex": "Used by the treatment and monitoring models; outcomes differ slightly between men and women.",
    "age": "Age in years. Older age raises MGUS progression risk.",
    "mgus_hgb": "Haemoglobin in g/dL. Low values can be an early sign of progression.",
    "creat": "Creatinine, a kidney blood test, in mg/dL. Typical 0.6-1.2; high may mean kidney strain.",
    "mspike": "M-spike: the abnormal protein level in g/dL. Above 1.5 is a known risk factor.",
}


def tip(term: str, text: str | None = None) -> str:
    """HTML for a word with a hover/tap explanation (works on desktop and phone)."""
    text = text or GLOSSARY.get(term, "")
    return (f"<span class='tip' tabindex='0'>{html.escape(term)}"
            f"<span class='tipbox'>{html.escape(text)}</span></span>")


def add_tips(md: str, terms=("prediction set", "defer", "unusual input", "urgent", "blocked", "sign-off",
                             "MDT", "FLT3", "MGUS", "M-spike", "MRD", "ELN 2022", "reflex tests", "drift")) -> str:
    """Add a hover tip to the first use of each glossary term in a Markdown string.

    One pass over the text, so a term is never matched inside a tip that was just inserted."""
    lookup = {t.lower(): t for t in terms}
    pattern = re.compile(r"(?<![\w-])(" + "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True)) + r")(?![\w-])",
                         re.IGNORECASE)
    seen = set()

    def _sub(m):
        key = lookup[m.group(1).lower()]
        if key in seen:
            return m.group(1)
        seen.add(key)
        return tip(m.group(1), GLOSSARY[key])
    return pattern.sub(_sub, md)


def datasets_md() -> str:
    out = ["Every feature in HaemaTrust is trained and tested on a **public** dataset, so anyone can check the results. "
           "No real patient from any hospital is used. Below is where each dataset comes from, how big it is, why it "
           "was chosen, which part of the app uses it, and what it cannot tell us.\n"]
    for d in DATASETS.values():
        out.append(f"### {d['name']}\n"
                   f"- **Source:** {d['source']} - [open dataset]({d['link']})\n"
                   f"- **Size:** {d['size']}\n"
                   f"- **Why chosen:** {d['why']}\n"
                   f"- **Used in the app:** {d['used_in']}\n"
                   f"- **Limits:** {d['limits']}\n")
    out.append("*No single open dataset follows one patient all the way from blood count to monitoring, so each agent "
               "uses the dataset that matches its step, and the full-journey scenario joins them together as a demonstration.*")
    return "\n".join(out)


def data_behind(parts) -> str:
    """One line naming the datasets behind the parts of a case, e.g. for a scenario card."""
    keys = [k for p in parts for k in PART_DATA[p]]
    return "; ".join(f"[{DATASETS[k]['name']}]({DATASETS[k]['link']})" for k in dict.fromkeys(keys))


def glossary_md() -> str:
    return "\n".join(f"- **{k}**: {v}" for k, v in GLOSSARY.items())


# YouTube ID of the 90-second guided tour shown at the top of the app (empty string hides the player).
TOUR_VIDEO_ID = "TOePRFUHpW0"
# Second, shared video: why AI agents, their benefits and safety, shown with Trust-Sentinel ("" hides it).
WHY_AGENTS_VIDEO_ID = "k60rONKJUDI"


def tour_embed(video_id: str = TOUR_VIDEO_ID, title: str = "HaemaTrust: 90-second guided tour") -> str:
    """HTML for a responsive 16:9 YouTube player, or "" when no video is set.

    Uses youtube-nocookie.com so no tracking cookies are set until the viewer presses play.
    """
    if not video_id:
        return ""
    return (f'<div class="tour"><div class="tour-frame"><iframe src="https://www.youtube-nocookie.com/embed/{video_id}?rel=0" '
            f'title="{title}" loading="lazy" allow="encrypted-media; picture-in-picture; fullscreen" '
            f'allowfullscreen></iframe></div>'
            f'<p class="tour-link">Cannot see the video? <a href="https://youtu.be/{video_id}" target="_blank" '
            f'rel="noopener">Watch it on YouTube</a>.</p></div>')
