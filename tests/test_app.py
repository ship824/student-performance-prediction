"""Checks for the predictions, the support rules, class uploads and every page.

Run:  python tests/test_app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

import config as C
import data as D
import support as S

PAGES = ["Predict a student", "Predict a class", "Explore the data", "Model performance", "About"]
WEAK = {"G1": 5, "G2": 5, "failures": 2, "absences": 20, "studytime": 1, "schoolsup": "no"}
STRONG = {"G1": 16, "G2": 17, "failures": 0, "absences": 2, "studytime": 3, "schoolsup": "no"}


def bundles():
    for s in C.SUBJECTS:
        for c in C.CHECKPOINTS:
            yield joblib.load(C.MODEL_DIR / f"{s}__{c}.joblib")


def open_page(page, subject="math", checkpoint="period2"):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    at.sidebar.radio[0].set_value(page)
    at.sidebar.selectbox[0].set_value(subject)
    at.sidebar.radio[1].set_value(checkpoint).run()
    assert not at.exception, at.exception
    return at


def upload(checkpoint, content: bytes):
    at = open_page("Predict a class", checkpoint=checkpoint)
    at.file_uploader[0].set_value(("class.csv", content, "text/csv")).run()
    assert not at.exception, at.exception
    return at


def test_every_page_renders():
    for page in PAGES:
        for subject in C.SUBJECTS:
            for checkpoint in C.CHECKPOINTS:
                assert open_page(page, subject, checkpoint).title


def test_form_gives_probability_verdict_and_plan():
    for checkpoint in C.CHECKPOINTS:
        at = open_page("Predict a student", checkpoint=checkpoint)
        for s in at.main.slider:
            s.set_value(5)
        at.main.button[0].click().run()
        assert not at.exception, at.exception
        assert "%" in at.metric[0].value
        text = " ".join(m.value for m in at.markdown)
        assert "Predicted to FAIL" in text and "tutoring" in text
        assert bool(at.info) == (checkpoint == "period1")   # target mark only makes sense early


def test_weak_fails_and_strong_passes():
    for b in bundles():
        weak, strong = S.predict(b["pipeline"], pd.DataFrame([WEAK, STRONG]), b["checkpoint"])
        assert S.verdict(weak) == "Fail" and S.priority(weak) == "High"
        assert S.verdict(strong) == "Pass" and S.priority(strong) == "None"


def test_inputs_never_push_the_wrong_way():
    for b in bundles():
        for col in b["features"]:
            low, high = C.RANGES[col]
            for g in (6, 9, 10, 12):
                rows = pd.DataFrame([{"G1": g, "G2": g, "failures": 1, "absences": 6, col: v}
                                     for v in range(low, high + 1)])
                steps = np.diff(S.predict(b["pipeline"], rows, b["checkpoint"])) * C.DIRECTION[col]
                assert (steps >= -1e-9).all(), (b["subject"], b["checkpoint"], col)


def test_support_rules():
    names = [a for a, _ in S.actions(WEAK, "period2")]
    assert len(names) == 5, names
    assert S.actions(STRONG, "period2") == []
    falling = STRONG | {"G1": 17, "G2": 14}
    assert [a for a, _ in S.actions(falling, "period2")] == ["Progress meeting with the student"]


def test_class_upload_matches_single_student():
    for sep in (",", ";"):
        at = upload("period2", D.template("period2").to_csv(index=False, sep=sep).encode("utf-8-sig"))
        assert not at.error, at.error
        assert at.metric[0].value == "3"
    b = joblib.load(C.MODEL_DIR / "math__period2.joblib")
    out = S.score_class(b, pd.DataFrame([STRONG, WEAK]))
    assert list(out["prediction"]) == ["Fail", "Pass"]      # most at risk first
    single = S.predict(b["pipeline"], pd.DataFrame([WEAK]), "period2")[0]
    assert abs(out["pass_probability"].iloc[0] - single) < 0.001


def test_bad_uploads_are_explained():
    for content, expected in ((b"student,G1\nA,10\n", "Missing column"),
                              (b"G1,G2,failures,absences\n10,99,0,1\n", "row(s) 2"),
                              (b"G1,G2,failures,absences\n10,,0,1\n", "G2 must be"),
                              (b"G1,G2,failures,absences\n", "no students"),
                              (b"", "could not be read")):
        at = upload("period2", content)
        assert at.error and expected in at.error[0].value, (content, at.error)


if __name__ == "__main__":
    import traceback
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception:
                failed += 1
                print(f"FAIL {name}")
                traceback.print_exc()
    sys.exit(1 if failed else 0)
