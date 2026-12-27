"""Train, compare and save the models that predict the final exam result.

Run:  python src/train.py            (both subjects, both checkpoints)
      python src/train.py --subject portuguese
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C
import data as D

SEED = 42
BASELINE = "Baseline (same chance for everyone)"


def candidates(features: list[str]) -> dict:
    return {
        BASELINE: DummyClassifier(strategy="prior"),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.5)),
        "Gradient boosting": HistGradientBoostingClassifier(
            max_iter=80, learning_rate=0.05, max_leaf_nodes=6, min_samples_leaf=15,
            monotonic_cst=[C.DIRECTION[f] for f in features], random_state=SEED),
    }


def folds(seed: int = SEED) -> StratifiedKFold:
    return StratifiedKFold(5, shuffle=True, random_state=seed)


def pick(X, y) -> str:
    """Choose by log loss, which rewards trustworthy probabilities and not only rankings."""
    scores = {name: cross_val_score(m, X, y, cv=folds(), scoring="neg_log_loss").mean()
              for name, m in candidates(list(X.columns)).items() if name != BASELINE}
    return max(scores, key=scores.get)


def evaluate(X, y) -> tuple[np.ndarray, pd.Series]:
    """Nested cross-validation: every student is scored by a model that never saw them.

    The choice of model is repeated inside each fold, so it cannot flatter the result.
    """
    probs = np.zeros(len(y))
    importance = []
    for train, test in folds(seed=7).split(X, y):
        name = pick(X.iloc[train], y.iloc[train])
        model = clone(candidates(list(X.columns))[name]).fit(X.iloc[train], y.iloc[train])
        probs[test] = model.predict_proba(X.iloc[test])[:, 1]
        perm = permutation_importance(model, X.iloc[test], y.iloc[test], scoring="roc_auc",
                                      n_repeats=10, random_state=SEED)
        importance.append(perm.importances_mean)
    return probs, pd.Series(np.mean(importance, axis=0), index=X.columns)


def train_one(df: pd.DataFrame, subject: str, checkpoint: str) -> dict:
    features = C.CHECKPOINTS[checkpoint]["features"]
    X, y = df[features].astype(float), df[C.TARGET_PASS]

    leaderboard = []
    for name, model in candidates(features).items():
        p = cross_val_predict(model, X, y, cv=folds(), method="predict_proba")[:, 1]
        leaderboard.append({"model": name,
                            "log_loss": round(float(log_loss(y, p)), 4),
                            "roc_auc": round(float(roc_auc_score(y, p)), 4),
                            "accuracy": round(float(accuracy_score(y, p >= C.PASS_THRESHOLD)), 4)})

    probs, importance = evaluate(X, y)
    failed = (y == 0).to_numpy()
    listed = probs < C.SUPPORT_THRESHOLD
    name = pick(X, y)
    bundle = {
        "pipeline": candidates(features)[name].fit(X, y),
        "model_name": name,
        "subject": subject,
        "checkpoint": checkpoint,
        "features": features,
        "typical_pass": X[y == 1].median().to_dict(),
        "n_students": len(df),
        "leaderboard": leaderboard,
        "importance": importance.sort_values(ascending=False).round(4).to_dict(),
        "evaluation": {
            "accuracy": round(float(accuracy_score(y, probs >= C.PASS_THRESHOLD)), 4),
            "baseline_accuracy": round(float(max(y.mean(), 1 - y.mean())), 4),
            "roc_auc": round(float(roc_auc_score(y, probs)), 4),
            "confusion_matrix": confusion_matrix(y, probs >= C.PASS_THRESHOLD).tolist(),
            "failed": int(failed.sum()),
            "failed_on_support_list": int((failed & listed).sum()),
            "support_list": int(listed.sum()),
        },
    }
    joblib.dump(bundle, C.MODEL_DIR / f"{subject}__{checkpoint}.joblib", compress=3)
    return bundle


def main(subjects: list[str]) -> None:
    path = C.REPORT_DIR / "metrics.json"
    summary = json.loads(path.read_text()) if path.exists() else {}
    for subject in subjects:
        df = D.load(subject)
        summary[subject] = {}
        for checkpoint in C.CHECKPOINTS:
            b = train_one(df, subject, checkpoint)
            summary[subject][checkpoint] = {
                k: b[k] for k in ("model_name", "leaderboard", "evaluation", "importance")}
            e = b["evaluation"]
            print(f"{subject:>10} | {checkpoint} | {b['model_name']:<20} "
                  f"accuracy {e['accuracy']:.2f}  AUC {e['roc_auc']:.2f}  "
                  f"failing students on support list {e['failed_on_support_list']}/{e['failed']} "
                  f"(list size {e['support_list']})")
    path.write_text(json.dumps(summary, indent=2))
    print(f"Metrics written to {path.relative_to(C.ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the final exam models")
    ap.add_argument("--subject", choices=[*C.SUBJECTS, "all"], default="all")
    choice = ap.parse_args().subject
    main(list(C.SUBJECTS) if choice == "all" else [choice])
