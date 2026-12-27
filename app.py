"""Final Exam Predictor - Streamlit interface.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

import config as C
import data as D
import support as S

st.set_page_config(page_title="Final Exam Predictor", page_icon="\N{GRADUATION CAP}",
                   layout="wide", initial_sidebar_state="expanded")

ACCENT = "#2d6a9f"
WARN = "#d98324"

st.markdown(
    """
    <style>
      .block-container {padding-top: 3rem; max-width: 1100px;}
      .verdict {border-radius: 10px; padding: 1.1rem 1.3rem; color: light-dark(#222, #f2f2f2);}
      .verdict .big {font-size: 1.6rem; font-weight: 700; line-height: 1.3;}
      .verdict .sub {font-size: 1rem; color: light-dark(#444, #cfcfcf);}
      .High   {background: light-dark(#fdecea, #3d1f1c); border-left: 6px solid #c0392b;}
      .Medium {background: light-dark(#fef6e6, #3a2c14); border-left: 6px solid #d98324;}
      .None   {background: light-dark(#eaf5ef, #17321f); border-left: 6px solid #2e7d4f;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------- loading
@st.cache_resource(show_spinner=False)
def load_bundle(subject: str, checkpoint: str):
    return joblib.load(C.MODEL_DIR / f"{subject}__{checkpoint}.joblib")


@st.cache_data(show_spinner=False)
def load_data(subject: str) -> pd.DataFrame:
    return D.load(subject)


def bar_chart(df: pd.DataFrame, x: str, y: str, x_title: str, y_title: str,
              percent: bool = False, height: int = 300):
    """Vertical bars with labelled axes."""
    fmt = ".0%" if percent else "d"
    scale = alt.Scale(domain=[0, 1]) if percent else alt.Undefined
    return (alt.Chart(df).mark_bar(color=ACCENT, cornerRadiusEnd=2)
            .encode(x=alt.X(f"{x}:O", title=x_title, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y(f"{y}:Q", title=y_title, scale=scale, axis=alt.Axis(format=fmt)),
                    tooltip=[alt.Tooltip(f"{c}:Q", format=".0%" if c == "pass_rate" else "d",
                                         title=c.replace("_", " "))
                             for c in df.columns if c != x])
            .properties(height=height))


# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("\N{GRADUATION CAP} Final Exam Predictor")
page = st.sidebar.radio("Page", ["Predict a student", "Predict a class", "Explore the data",
                                 "Model performance", "About"], label_visibility="collapsed")
st.sidebar.divider()
subject = st.sidebar.selectbox("Subject", list(C.SUBJECTS), format_func=str.title)
checkpoint = st.sidebar.radio("Point in the year", list(C.CHECKPOINTS), index=1,
                              format_func=lambda c: C.CHECKPOINTS[c]["label"])
st.sidebar.caption(C.CHECKPOINTS[checkpoint]["blurb"])

if not all((C.MODEL_DIR / f"{s}__{c}.joblib").exists() for s in C.SUBJECTS for c in C.CHECKPOINTS):
    st.error("Trained models are missing. Run `python src/train.py`, then reload this page.")
    st.stop()

context = f"{subject.title()} · {C.CHECKPOINTS[checkpoint]['label'].lower()} · " \
          f"pass mark {C.PASS_MARK} out of {C.GRADE_MAX}"


# ----------------------------------------------------------------------------- one student
def show_result(rec: dict) -> None:
    bundle = load_bundle(subject, checkpoint)
    prob = float(S.predict(bundle["pipeline"], pd.DataFrame([rec]), checkpoint)[0])
    level = S.priority(prob)
    headline = {"High": "Predicted to FAIL the final exam",
                "Medium": "Predicted to pass, but at risk",
                "None": "Predicted to PASS the final exam"}[level]
    detail = {"High": "High priority: arrange support as soon as possible.",
              "Medium": "Medium priority: some support now could make the pass secure.",
              "None": "No extra support needed at the moment. Keep monitoring as usual."}[level]

    st.divider()
    left, right = st.columns([1, 2], vertical_alignment="center")
    left.metric("Probability of passing", S.format_prob(prob))
    right.markdown(f'<div class="verdict {level}"><div class="big">{headline}</div>'
                   f'<div class="sub">{detail}</div></div>', unsafe_allow_html=True)
    st.progress(prob)

    st.subheader("Support plan" if level != "None" else "Things to keep an eye on")
    plan = S.actions(rec, checkpoint)
    for action, reason in plan:
        st.markdown(f"- **{action}.** {reason}")
    if not plan:
        st.write("Nothing in this student's record stands out." if level == "None" else
                 "No single cause stands out, so start with a conversation with the student.")
    if checkpoint == "period1" and level != "None":
        target = S.target_mark(load_bundle(subject, "period2")["pipeline"], rec)
        if target is not None:
            st.info(f"**Target:** a second-period mark of **{target} or more** would bring the "
                    f"chance of passing to at least {C.SUPPORT_THRESHOLD:.0%}.")

    st.subheader("What is behind this prediction")
    st.dataframe(S.drivers(bundle, rec, prob), hide_index=True, width="stretch")
    st.caption("Each effect compares this student with a typical student who passed, one input at "
               "a time. Study time and school support shape the support plan, not the probability.")


if page == "Predict a student":
    st.title("Will this student pass the final exam?")
    st.caption(context)

    with st.form("student"):
        c1, c2 = st.columns(2, gap="large")
        rec = {}
        with c1:
            st.subheader("Results so far this year")
            rec["G1"] = st.slider("First-period mark (out of 20)", *C.RANGES["G1"], 10)
            if checkpoint == "period2":
                rec["G2"] = st.slider("Second-period mark (out of 20)", *C.RANGES["G2"], 10)
            rec["absences"] = st.number_input("Absences this year", *C.RANGES["absences"], 4)
        with c2:
            st.subheader("Study record")
            rec["failures"] = st.selectbox("Classes failed in the past", [0, 1, 2, 3],
                                           format_func=lambda n: "3 or more" if n == 3 else str(n))
            rec["studytime"] = st.selectbox("Weekly study time", list(C.STUDYTIME_LABELS), index=1,
                                            format_func=C.STUDYTIME_LABELS.get)
            rec["schoolsup"] = st.radio("Already receiving extra school support?", ["no", "yes"],
                                        format_func=str.title, horizontal=True)
        submitted = st.form_submit_button("Predict final exam result", type="primary",
                                          width="stretch")
    if submitted:
        show_result(rec)


# ----------------------------------------------------------------------------- whole class
elif page == "Predict a class":
    st.title("Which students need support?")
    st.caption(context)
    needed = C.CHECKPOINTS[checkpoint]["features"]
    st.write("Upload a CSV with one row per student. The list comes back with the students most "
             "at risk first, and suggested support for each one.")
    with st.expander("Columns to include"):
        st.markdown("\n".join(
            [f"- `{c}`: {C.LABELS[c].lower()}, {C.RANGES[c][0]} to {C.RANGES[c][1]}" for c in needed]
            + ["- `studytime` (optional): weekly study time. 1 is under 2 hours, 2 is 2 to 5, "
               "3 is 5 to 10, 4 is over 10",
               "- `schoolsup` (optional): already receiving extra school support, yes or no",
               "- Any other columns, such as a student name, are kept in the results."]))
    st.download_button("Download a template CSV",
                       D.template(checkpoint).to_csv(index=False).encode("utf-8-sig"),
                       file_name="class_template.csv", mime="text/csv")

    up = st.file_uploader("Class list (CSV)", type="csv")
    if up is not None:
        try:
            frame, problems = D.check_class_list(D.read_class_list(up.getvalue()), checkpoint)
        except (pd.errors.ParserError, pd.errors.EmptyDataError):
            frame, problems = None, ["This file could not be read as a CSV."]
        if problems:
            for p in problems:
                st.error(p)
        else:
            out = S.score_class(load_bundle(subject, checkpoint), frame)
            k1, k2, k3 = st.columns(3)
            k1.metric("Students", len(out))
            k2.metric("Predicted to fail", int((out["prediction"] == "Fail").sum()))
            k3.metric("Need support", int((out["support_priority"] != "None").sum()))

            only = st.toggle("Show only students who need support", value=True)
            view = out[out["support_priority"] != "None"] if only else out
            results = ["pass_probability", "prediction", "support_priority", "suggested_support"]
            others = [c for c in out.columns if c not in results]
            # Names first, then the results, then the numbers they came from.
            text = [c for c in others if c not in C.LABELS]
            view = view[text[:2] + results + [c for c in others if c not in text[:2]]]
            if view.empty:
                st.success("No student in this class needs extra support at the moment.")
            else:
                st.dataframe(view, hide_index=True, width="stretch", column_config={
                    "pass_probability": st.column_config.ProgressColumn(
                        "Chance of passing", min_value=0.0, max_value=1.0, format="percent"),
                    "prediction": "Prediction",
                    "support_priority": "Support priority",
                    "suggested_support": st.column_config.TextColumn("Suggested support",
                                                                     width="large"),
                })
            st.download_button("Download full results", out.to_csv(index=False).encode("utf-8-sig"),
                               file_name="support_list.csv", mime="text/csv", type="primary")


# ----------------------------------------------------------------------------- explore
elif page == "Explore the data":
    st.title("Explore the data")
    st.caption(f"{subject.title()} · the past students the models learned from")
    view = load_data(subject)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Students", len(view))
    k2.metric("Passed", f"{view[C.TARGET_PASS].mean():.0%}")
    k3.metric("Mean final mark", f"{view[C.TARGET_GRADE].mean():.1f}")
    k4.metric("Mean absences", f"{view['absences'].mean():.1f}")

    st.subheader("Earlier marks and the final result")
    mark = "G2" if checkpoint == "period2" else "G1"
    by_mark = (view.groupby(mark)[C.TARGET_PASS].agg(pass_rate="mean", students="size")
               .reset_index())
    st.altair_chart(bar_chart(by_mark, mark, "pass_rate", C.LABELS[mark], "Share who passed",
                              percent=True), width="stretch")
    st.caption("Hover over a bar to see how many students it covers. Some marks have very few.")

    st.subheader("Final marks")
    hist = view[C.TARGET_GRADE].value_counts().sort_index().rename("students")
    hist = hist.rename_axis("final_mark").reset_index()
    st.altair_chart(bar_chart(hist, "final_mark", "students", "Final mark", "Students"),
                    width="stretch")
    zeros = int((view[C.TARGET_GRADE] == 0).sum())
    st.caption(f"A pass needs {C.PASS_MARK} out of {C.GRADE_MAX}. {zeros} students have a final "
               "mark of zero.")

    st.subheader("Pass rate by factor")
    factor = st.selectbox("Factor", list(C.EXPLORE_FACTORS), format_func=C.EXPLORE_FACTORS.get)
    agg = (view.groupby(factor)[C.TARGET_PASS].agg(pass_rate="mean", students="size").reset_index()
           .round({"pass_rate": 2}))
    cl, cr = st.columns([2, 1])
    cl.altair_chart(bar_chart(agg, factor, "pass_rate", C.EXPLORE_FACTORS[factor].split(" (")[0],
                              "Share who passed", percent=True), width="stretch")
    cr.dataframe(agg, hide_index=True, width="stretch", column_config={
        "pass_rate": st.column_config.NumberColumn("Passed", format="percent"),
        "students": "Students"})
    if factor not in C.DIRECTION:
        st.caption("This factor is shown for interest. It does not affect the predicted probability.")

    st.subheader("Link with the final mark")
    corr = (view[C.EXPLORE_NUMERIC + [C.TARGET_GRADE]].corr()[C.TARGET_GRADE]
            .drop(C.TARGET_GRADE).rename("r").rename_axis("column").reset_index())
    names = C.LABELS | {k: v.split(" (")[0] for k, v in C.EXPLORE_FACTORS.items()} | {
        "age": "Age", "traveltime": "Travel time", "famrel": "Family relationships",
        "freetime": "Free time", "Walc": "Weekend alcohol", "health": "Health"}
    corr["column"] = corr["column"].map(names)
    st.altair_chart(
        alt.Chart(corr).mark_bar(cornerRadiusEnd=2).encode(
            x=alt.X("r:Q", title="Correlation with the final mark"),
            y=alt.Y("column:N", sort=alt.EncodingSortField("r", order="descending"), title=None,
                    axis=alt.Axis(labelLimit=220)),
            color=alt.condition("datum.r >= 0", alt.value(ACCENT), alt.value(WARN)),
            tooltip=[alt.Tooltip("column:N", title="factor"), alt.Tooltip("r:Q", format=".2f")],
        ).properties(height=380), width="stretch")

    with st.expander("Browse the raw rows"):
        st.dataframe(view.drop(columns=["subject"]), width="stretch", hide_index=True)


# ----------------------------------------------------------------------------- performance
elif page == "Model performance":
    st.title("How far can you trust it?")
    st.caption(context)
    b = load_bundle(subject, checkpoint)
    e = b["evaluation"]
    st.write(f"Tested on {b['n_students']} past students. Each one was predicted by a model that "
             "had never seen them.")

    k1, k2, k3 = st.columns(3)
    k1.metric("Pass or fail predicted correctly", f"{e['accuracy']:.0%}",
              help=f"Predicting a pass for everyone would score {e['baseline_accuracy']:.0%}.")
    k2.metric("Failing students put forward for support",
              f"{e['failed_on_support_list'] / e['failed']:.0%}",
              help="Of the students who went on to fail, the share with a chance of passing "
                   f"below {C.SUPPORT_THRESHOLD:.0%}.")
    k3.metric("Students put forward in total", f"{e['support_list'] / b['n_students']:.0%}")

    missed = e["failed"] - e["failed_on_support_list"]
    extra = e["support_list"] - e["failed_on_support_list"]
    st.write(f"Of the {e['failed']} students who failed, {e['failed_on_support_list']} would have "
             f"been put forward for support and **{missed} missed**. Another {extra} would have "
             "been offered support and passed.")

    st.subheader("Predictions against real results")
    st.dataframe(pd.DataFrame(e["confusion_matrix"], index=["Really failed", "Really passed"],
                              columns=["Predicted to fail", "Predicted to pass"]), width="stretch")

    st.subheader("What the model relies on")
    imp = pd.Series(b["importance"]).clip(lower=0).rename("importance").rename_axis("col").reset_index()
    imp["col"] = imp["col"].map(C.LABELS)
    st.altair_chart(
        alt.Chart(imp).mark_bar(color=ACCENT, cornerRadiusEnd=2).encode(
            x=alt.X("importance:Q", title="Loss of ranking accuracy (AUC) without this input"),
            y=alt.Y("col:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
            tooltip=[alt.Tooltip("col:N", title="input"), alt.Tooltip("importance:Q", format=".3f")],
        ).properties(height=180), width="stretch")

    st.subheader("Models compared")
    st.write(f"Selected: **{b['model_name']}**")
    st.dataframe(pd.DataFrame(b["leaderboard"]).rename(columns={
        "model": "Model", "log_loss": "Log loss (lower is better)", "roc_auc": "ROC AUC",
        "accuracy": "Accuracy"}), hide_index=True, width="stretch")
    st.caption("The model with the lowest log loss is used, because that measures how trustworthy "
               "the probabilities are.")


# ----------------------------------------------------------------------------- about
else:
    st.title("About this project")
    st.markdown(
        f"""
**What it does.** It estimates each student's probability of passing the final exam from their
results earlier in the year, predicts pass or fail, and suggests support for students at risk.

**When to use it.** After the first period there is the most time to help. After the second period
the prediction is more accurate. Running it at both points shows how a
student's chances have changed.

**What the prediction uses.** Period marks, past class failures and absences. Personal and family
details are not used: they did not improve accuracy when tested, and a student should not be judged
on them.

**How to read the result**

| Chance of passing | Prediction | Support priority |
|---|---|---|
| Below {C.PASS_THRESHOLD:.0%} | Fail | High |
| {C.PASS_THRESHOLD:.0%} to {C.SUPPORT_THRESHOLD:.0%} | Pass, but at risk | Medium |
| {C.SUPPORT_THRESHOLD:.0%} or more | Pass | None |

**Where the support plan comes from.** The suggestions follow simple rules, such as tutoring when
the latest mark is below {C.PASS_MARK}, or attendance follow-up from {C.HIGH_ABSENCES} absences. They
are not learned from data, and the project has no evidence of how much each one raises a mark.

**Data.** The UCI *Student Performance* dataset by Paulo Cortez and Alice Silva: 395 mathematics
and 649 Portuguese students at two schools in Portugal, 2005-06. Its final mark (G3) stands in for
the final exam result here.

**Limits**

- It learned from two Portuguese schools in the mid-2000s. Check it against your own past results
  before relying on it.
- The absence count in the data is a single total per student, not one per period, so an early
  count may understate the risk.
- It misses some students who go on to fail. Teachers should add anyone they are worried about.
- Use it to offer help, never to hold a student back.
        """
    )