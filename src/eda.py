"""Exploratory analysis: writes a summary and figures into reports/."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config as C
import data as D

BLUE, ORANGE = "#2d6a9f", "#d98324"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.bbox": "tight", "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 9, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
})


def pass_rate_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.groupby(col)[C.TARGET_PASS].agg(pass_rate="mean", students="size")


def make_figures(df: pd.DataFrame) -> list:
    paths = []

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, s in zip(axes, C.SUBJECTS):
        counts = df[df.subject == s][C.TARGET_GRADE].value_counts().sort_index()
        ax.bar(counts.index, counts.values, color=[ORANGE if g < C.PASS_MARK else BLUE
                                                   for g in counts.index])
        ax.set(title=s.title(), xlabel="Final mark (0-20)", ylabel="Students")
    fig.suptitle("Final marks (orange = fail)", y=1.03)
    paths.append(C.FIG_DIR / "final_marks.png")
    fig.savefig(paths[-1]); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, col in zip(axes, ("G1", "G2")):
        rate = pass_rate_by(df, col)["pass_rate"]
        ax.bar(rate.index, rate.values, color=BLUE)
        ax.set(title=C.LABELS[col], xlabel="Mark (0-20)", ylabel="Share who passed", ylim=(0, 1))
    paths.append(C.FIG_DIR / "pass_rate_by_mark.png")
    fig.savefig(paths[-1]); plt.close(fig)

    corr = correlations(df)[::-1]
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.barh(corr.index, corr.values, color=[BLUE if v > 0 else ORANGE for v in corr.values])
    ax.set(title="Correlation with final mark", xlabel="Pearson r")
    paths.append(C.FIG_DIR / "correlations.png")
    fig.savefig(paths[-1]); plt.close(fig)
    return paths


def correlations(df: pd.DataFrame) -> pd.Series:
    return (df[C.EXPLORE_NUMERIC + [C.TARGET_GRADE]].corr()[C.TARGET_GRADE]
            .drop(C.TARGET_GRADE).sort_values(key=abs, ascending=False))


def main() -> None:
    df = D.load_all()
    absences = pd.cut(df["absences"], [-1, 0, 4, 9, 19, 100],
                      labels=["0", "1-4", "5-9", "10-19", "20+"])
    by_absence = df.groupby(absences, observed=True)[C.TARGET_PASS].agg(
        pass_rate="mean", students="size")
    figs = make_figures(df)
    lines = ["# Exploratory analysis", "",
             f"{len(df)} records ({', '.join(f'{s}: {(df.subject == s).sum()}' for s in C.SUBJECTS)}), "
             f"{int(df.isna().sum().sum())} missing values.", ""]
    for title, table in (("Pass rate by subject", pass_rate_by(df, "subject")),
                         ("Pass rate by past failures", pass_rate_by(df, "failures")),
                         ("Pass rate by absences", by_absence),
                         ("Correlation with the final mark", correlations(df).to_frame("r"))):
        lines += [f"## {title}", "", table.round(3).to_markdown(), ""]
    lines += ["## Figures", ""] + [f"![{p.stem}](figures/{p.name})" for p in figs] + [""]
    out = C.REPORT_DIR / "eda.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out.relative_to(C.ROOT)} and {len(figs)} figures")


if __name__ == "__main__":
    main()
