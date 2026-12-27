"""Loading the UCI student performance data and checking uploaded class lists."""
from __future__ import annotations

import io

import pandas as pd

import config as C


def load(subject: str = "math") -> pd.DataFrame:
    """One subject's students, with the pass/fail target added."""
    if subject not in C.SUBJECTS:
        raise ValueError(f"subject must be one of {list(C.SUBJECTS)}")
    df = pd.read_csv(C.DATA_DIR / C.SUBJECTS[subject], sep=";")
    df[C.TARGET_PASS] = (df[C.TARGET_GRADE] >= C.PASS_MARK).astype(int)
    df["subject"] = subject
    return df


def load_all() -> pd.DataFrame:
    """Both subjects stacked, for the exploratory report."""
    return pd.concat([load(s) for s in C.SUBJECTS], ignore_index=True)


def template(checkpoint: str) -> pd.DataFrame:
    """Example class list with the columns the class page expects."""
    df = pd.DataFrame({
        "student": ["Student A", "Student B", "Student C"],
        "G1": [7, 11, 15], "G2": [6, 10, 16], "failures": [1, 0, 0],
        "absences": [14, 4, 2], "studytime": [1, 2, 3], "schoolsup": ["no", "no", "no"],
    })
    return df if checkpoint == "period2" else df.drop(columns="G2")


def read_class_list(raw: bytes) -> pd.DataFrame:
    """Read a CSV separated by commas or semicolons, whichever the spreadsheet used."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    header = text.lstrip().split("\n", 1)[0]
    sep = ";" if header.count(";") > header.count(",") else ","
    df = pd.read_csv(io.StringIO(text), sep=sep).dropna(how="all")
    df.columns = [str(c).strip() for c in df.columns]
    return df.reset_index(drop=True)


def check_class_list(df: pd.DataFrame, checkpoint: str) -> tuple[pd.DataFrame, list[str]]:
    """Return the list with clean numbers, and any problems in plain words."""
    needed = C.CHECKPOINTS[checkpoint]["features"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        return df, [f"Missing column(s): {', '.join(missing)}"]
    if df.empty:
        return df, ["The file has no students in it."]

    out, problems = df.copy(), []
    for col in needed + ["studytime"]:
        if col not in out.columns:
            continue
        low, high = C.RANGES[col]
        values = pd.to_numeric(out[col], errors="coerce")
        bad = ~values.between(low, high)
        if col == "studytime":          # optional, so a blank is fine
            bad &= df[col].notna()
        if bad.any():
            # +2: one for the header row, one because spreadsheets count from 1
            rows = [str(i + 2) for i in out.index[bad]]
            shown = ", ".join(rows[:8]) + (" ..." if len(rows) > 8 else "")
            problems.append(f"{col} must be a number from {low} to {high}. Check row(s) {shown}.")
        out[col] = values
    return out, problems
