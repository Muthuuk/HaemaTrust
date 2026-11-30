"""The five predictive tools the agents call. Each tool exposes fit(), predict()
and an explain() that returns evidence a clinician can check."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (f1_score, balanced_accuracy_score, roc_auc_score, accuracy_score,
                             confusion_matrix)
from .trust import SplitConformal, OODGuard, expected_calibration_error
from .data import FBC_FEATURES

SEED = 42


# ======================================================== 1. FBC triage tool
class FBCTriage:
    """Classifies an FBC into an anaemia pattern, with calibrated probabilities,
    a conformal prediction set and an OOD flag. Tree model chosen for accuracy;
    logistic regression kept as a transparent comparator."""

    def __init__(self, alpha: float = 0.1):
        self.le = LabelEncoder()
        self.alpha = alpha

    def benchmark(self, df: pd.DataFrame) -> dict:
        X, y = df[FBC_FEATURES].values, self.le.fit_transform(df["Diagnosis"])
        cands = {
            "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)),
            "Random forest": RandomForestClassifier(n_estimators=400, random_state=SEED, class_weight="balanced"),
            "Gradient boosting": HistGradientBoostingClassifier(random_state=SEED, max_iter=300, learning_rate=0.08),
        }
        skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
        res = {}
        for name, m in cands.items():
            p = cross_val_predict(m, X, y, cv=skf, method="predict_proba")
            res[name] = {"macro_f1": f1_score(y, p.argmax(1), average="macro"),
                         "balanced_acc": balanced_accuracy_score(y, p.argmax(1)),
                         "auroc_ovr": roc_auc_score(y, p, multi_class="ovr"),
                         "ece": expected_calibration_error(y, p)}
        return res

    def fit(self, df: pd.DataFrame):
        X, y = df[FBC_FEATURES].values, self.le.fit_transform(df["Diagnosis"])
        # 60% train, 20% conformal calibration, 20% held-out test
        Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)
        Xcal, Xte, ycal, yte = train_test_split(Xtmp, ytmp, test_size=0.5, stratify=ytmp, random_state=SEED)
        # random forest was best in cross-validation; isotonic calibration fixes its over/under-confidence
        base = RandomForestClassifier(n_estimators=400, random_state=SEED, class_weight="balanced")
        self.model = CalibratedClassifierCV(base, cv=5, method="isotonic").fit(Xtr, ytr)
        self.conformal = SplitConformal(self.alpha).fit(self.model.predict_proba(Xcal), ycal)
        self.ood = OODGuard().fit(Xtr)
        self.Xtr, self.ytr, self.Xte, self.yte = Xtr, ytr, Xte, yte
        p = self.model.predict_proba(Xte)
        sets = self.conformal.predict_sets(p)
        self.test_report = {
            "macro_f1": f1_score(yte, p.argmax(1), average="macro"),
            "balanced_acc": balanced_accuracy_score(yte, p.argmax(1)),
            "auroc_ovr": roc_auc_score(yte, p, multi_class="ovr"),
            "ece": expected_calibration_error(yte, p),
            "conformal_coverage": SplitConformal.coverage(sets, yte),
            "mean_set_size": float(np.mean([len(s) for s in sets])),
            "deferral_rate": float(np.mean([len(s) != 1 for s in sets])),
            "auto_accuracy": float(np.mean([s == [t] for s, t in zip(sets, yte) if len(s) == 1])),
            "confusion": confusion_matrix(yte, p.argmax(1)).tolist(),
            "classes": list(self.le.classes_), "n_test": int(len(yte)),
        }
        return self

    def predict(self, record: dict) -> dict:
        x = np.array([[float(record[f]) for f in FBC_FEATURES]])
        p = self.model.predict_proba(x)[0]
        s = self.conformal.predict_sets(p[None])[0]
        return {"label": self.le.classes_[p.argmax()], "probability": float(p.max()),
                "probabilities": dict(zip(self.le.classes_, map(float, p))),
                "prediction_set": [self.le.classes_[i] for i in s],
                "ood": bool(self.ood.is_ood(x)[0]),
                "defer_to_human": bool(len(s) != 1 or self.ood.is_ood(x)[0])}


# ======================================================== 2. Morphology tool
def _cell_features(img_rgb: np.ndarray) -> np.ndarray:
    """HOG shape features + HSV colour histogram for one cell crop (64x64)."""
    from skimage.feature import hog
    from skimage.color import rgb2gray, rgb2hsv
    from skimage.transform import resize
    im = resize(img_rgb, (64, 64), anti_aliasing=True)
    h = hog(rgb2gray(im), orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
    hsv = rgb2hsv(im)
    col = np.concatenate([np.histogram(hsv[..., c], bins=12, range=(0, 1))[0] / 4096 for c in range(3)])
    size = np.array([img_rgb.shape[0] * img_rgb.shape[1] / 1e4, img_rgb.shape[0] / max(1, img_rgb.shape[1])])
    return np.concatenate([h, col, size])


class MorphologyTool:
    """Identifies RBC / WBC / platelet crops from a blood smear. Splits by slide
    image so no slide appears in both training and test sets (prevents leakage)."""

    def build(self, img_dir, boxes: pd.DataFrame, max_rbc_per_img: int = 3):
        from skimage.io import imread
        rows, feats = [], []
        rng = np.random.default_rng(SEED)
        for fn, g in boxes.groupby("filename"):
            p = img_dir / fn
            if not p.exists():
                continue
            img = imread(p)
            rbc = g[g.cell_type == "RBC"]
            keep = pd.concat([g[g.cell_type != "RBC"],
                              rbc.sample(min(len(rbc), max_rbc_per_img), random_state=int(rng.integers(1e6)))])
            for _, b in keep.iterrows():
                crop = img[max(0, b.ymin):b.ymax, max(0, b.xmin):b.xmax]
                if crop.size == 0 or min(crop.shape[:2]) < 6:
                    continue
                feats.append(_cell_features(crop))
                rows.append((fn, b.cell_type))
        self.meta = pd.DataFrame(rows, columns=["filename", "cell_type"])
        self.X = np.vstack(feats)
        return self

    def fit_evaluate(self) -> dict:
        y = self.meta.cell_type.values
        gss = GroupShuffleSplit(1, test_size=0.25, random_state=SEED)
        tr, te = next(gss.split(self.X, y, groups=self.meta.filename))
        self.model = HistGradientBoostingClassifier(random_state=SEED, max_iter=300,
                                                    class_weight="balanced").fit(self.X[tr], y[tr])
        pred = self.model.predict(self.X[te])
        labels = ["RBC", "WBC", "Platelets"]
        self.test_idx = te
        return {"accuracy": accuracy_score(y[te], pred),
                "macro_f1": f1_score(y[te], pred, average="macro"),
                "per_class_f1": dict(zip(labels, f1_score(y[te], pred, labels=labels, average=None).tolist())),
                "confusion": confusion_matrix(y[te], pred, labels=labels).tolist(), "labels": labels,
                "n_train": int(len(tr)), "n_test": int(len(te)),
                "n_test_images": int(self.meta.filename.iloc[te].nunique())}


# ======================================================== 3. Genomic subtype tool
class GenomicSubtyper:
    """ALL vs AML from gene expression. Uses the original train/independent split
    of Golub et al. (1999); sparse (L1) logistic regression so the model names a
    short, checkable list of genes."""

    @staticmethod
    def _clip(X):
        return np.clip(X.values.astype(float), 20, 16000)   # floor/ceiling as in Dudoit et al. (2002)

    def fit_evaluate(self, Xtr, ytr, Xte, yte, genes) -> dict:
        Ar, Br = self._clip(Xtr), self._clip(Xte)
        # keep genes that vary meaningfully across training samples (max/min > 5, max-min > 500)
        keep = (Ar.max(0) / Ar.min(0) > 5) & (Ar.max(0) - Ar.min(0) > 500)
        A, B = np.log10(Ar), np.log10(Br)
        self.keep, self.genes = keep, np.array(genes)[keep]
        self.scaler = StandardScaler().fit(A[:, keep])
        self.model = LogisticRegression(penalty="l1", solver="liblinear", C=0.3, max_iter=5000)
        yb = (ytr.values == "AML").astype(int)
        self.model.fit(self.scaler.transform(A[:, keep]), yb)
        p = self.model.predict_proba(self.scaler.transform(B[:, keep]))[:, 1]
        yt = (yte.values == "AML").astype(int)
        coef = self.model.coef_[0]
        top = np.argsort(-np.abs(coef))[:10]
        return {"n_genes_after_filter": int(keep.sum()), "n_genes_used": int((coef != 0).sum()),
                "test_accuracy": accuracy_score(yt, p > 0.5), "test_auroc": roc_auc_score(yt, p),
                "errors": int(((p > 0.5) != yt).sum()), "n_test": int(len(yt)),
                "top_genes": [(self.genes[i].split(" | ")[0][:40], float(coef[i])) for i in top if coef[i] != 0]}
