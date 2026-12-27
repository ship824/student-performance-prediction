"""Turning a prediction into a verdict, a priority and a list of support actions.

The probability comes from the model. The actions come from the plain rules below, so a
teacher can see exactly why each one was suggested and change them in one place.
"""
from __future__ import annotations

import pandas as pd

import config as C


def verdict(prob: float) -> str:
    return "Pass" if prob >= C.PASS_THRESHOLD else "Fail"


def priority(prob: float) -> str:
    if prob < C.PASS_THRESHOLD:
        return "High"
    return "Medium" if prob < C.SUPPORT_THRESHOLD else "None"


def format_prob(prob: float) -> str:
    """Never claim certainty: the ends of the scale read as 'under 1%' and 'over 99%'."""
    if prob < 0.01:
        return "Under 1%"
    return "Over 99%" if prob > 0.99 else f"{prob:.0%}"


def predict(pipeline, frame: pd.DataFrame, checkpoint: str):
    """Probability of passing the final exam for each row."""
    return pipeline.predict_proba(frame[C.CHECKPOINTS[checkpoint]["features"]].astype(float))[:, 1]


def actions(record: dict, checkpoint: str) -> list[tuple[str, str]]:
    """(action, reason) pairs for one student, most urgent first."""
    marks = [record[m] for m in C.CHECKPOINTS[checkpoint]["marks"]]
    latest = marks[-1]
    out = []
    if latest < C.PASS_MARK:
        out.append(("Subject tutoring before the final exam",
                    f"Latest mark is {latest:g}, below the pass mark of {C.PASS_MARK}."))
    elif latest <= C.CLOSE_TO_PASS_MARK:
        out.append(("Practice papers and targeted revision",
                    f"Latest mark is {latest:g}, only just above the pass mark of {C.PASS_MARK}."))
    if len(marks) == 2 and marks[0] - marks[1] >= C.FALLING_MARKS:
        out.append(("Progress meeting with the student",
                    f"Marks fell from {marks[0]:g} to {marks[1]:g} between periods."))
    if record["failures"] > 0:
        out.append(("Revisit topics from earlier failed classes",
                    f"Past class failures: {_failures(record['failures'])}."))
    if record["absences"] >= C.HIGH_ABSENCES:
        out.append(("Attendance follow-up",
                    f"{record['absences']:g} absences this year."))
    study = record.get("studytime")
    if study is not None and not pd.isna(study) and study == 1:
        out.append(("Agree a weekly study plan", "Studies for under 2 hours a week."))
    if str(record.get("schoolsup", "")).strip().lower() == "no" and latest < C.PASS_MARK:
        out.append(("Enrol in extra school support", "Not receiving any at the moment."))
    return out


def _failures(n: float) -> str:
    return "3 or more" if n >= 3 else f"{n:g}"


def target_mark(pipeline_period2, record: dict) -> int | None:
    """Lowest second-period mark that would take the student off the support list.

    Never below the pass mark, since aiming for a failing mark would be poor advice.
    """
    trial = pd.DataFrame([{**record, "G2": m} for m in range(C.GRADE_MAX + 1)])
    probs = predict(pipeline_period2, trial, "period2")
    return next((m for m, p in enumerate(probs)
                 if m >= C.PASS_MARK and p >= C.SUPPORT_THRESHOLD), None)


def drivers(bundle: dict, record: dict, prob: float) -> pd.DataFrame:
    """How far each input moves this student from a typical student who passed.

    Each input in turn is swapped for the typical value; the change in probability,
    in percentage points, is that input's effect.
    """
    rows = []
    for col in bundle["features"]:
        typical = bundle["typical_pass"][col]
        swapped = pd.DataFrame([{**record, col: typical}])
        change = prob - predict(bundle["pipeline"], swapped, bundle["checkpoint"])[0]
        rows.append({"Input": C.LABELS[col], "This student": f"{record[col]:g}",
                     "Typical passing student": f"{typical:g}",
                     "Effect on chance of passing": f"{100 * change:+.0f} points"
                     if abs(change) >= 0.005 else "No real effect"})
    return pd.DataFrame(rows)


def score_class(bundle: dict, frame: pd.DataFrame) -> pd.DataFrame:
    """Add prediction, priority and actions to a class list, most at risk first."""
    checkpoint = bundle["checkpoint"]
    probs = predict(bundle["pipeline"], frame, checkpoint)
    out = frame.copy()
    out["pass_probability"] = probs.round(3)
    # Decided on the unrounded value, so this always agrees with the single-student page.
    out["prediction"] = [verdict(p) for p in probs]
    out["support_priority"] = [priority(p) for p in probs]
    out["suggested_support"] = [
        "; ".join(a for a, _ in actions(r, checkpoint)) if p < C.SUPPORT_THRESHOLD else ""
        for r, p in zip(frame.to_dict("records"), probs)
    ]
    return out.iloc[probs.argsort(kind="stable")]
