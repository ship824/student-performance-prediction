# Final Exam Predictor

Predicts whether a student will pass their final exam from their results earlier in the
year, so that students at risk can be given support in time.

![A student predicted to fail, with a support plan](assets/screenshot_student_at_risk.png)

## Contents

- [Overview of the app](#overview-of-the-app)
- [Requirements](#requirements)
- [Run it](#run-it)
- [What the prediction uses](#what-the-prediction-uses)
- [Results](#results)
- [Class list format](#class-list-format)
- [Project layout](#project-layout)
- [Limits](#limits)

## Overview of the app

Choose the subject (mathematics or Portuguese) and the point in the year in the sidebar.
Every page follows that choice, except About.

### 1. Predict a student

Enter the student's marks, absences and study record. The app shows:

- the probability of passing the final exam
- a pass or fail prediction, with a support priority
- a support plan, with the reason for each suggestion
- what is behind the prediction, compared with a typical student who passed

| Chance of passing | Prediction | Support priority |
|---|---|---|
| Below 50% | Fail | High |
| 50% to 75% | Pass, but at risk | Medium |
| 75% or more | Pass | None |

The screenshot at the top shows a student after the second period. After the first period,
students at risk also get a **target mark** for the second period:

![Prediction after the first period, with a target mark](assets/screenshot_first_period.png)

### 2. Predict a class

Upload a CSV of the whole class. Students most at risk come first, each with suggested
support, and the full results can be downloaded.

![Class list sorted by risk](assets/screenshot_class.png)

### 3. Explore the data

Charts of the past students the models learned from: how earlier marks relate to the final
result, and pass rates by factor.

![Data explorer](assets/screenshot_explore.png)

### 4. Model performance

How often the predictions were right on students the model had not seen, how many failing
students were caught, and how many were missed.

![Model performance](assets/screenshot_performance.png)

### 5. About

A short guide to reading the results, where the data comes from, and the limits.

## Requirements

- Python 3.10 or newer (tested on 3.10)
- The packages in `requirements.txt`:

| Package | Version | Used for |
|---|---|---|
| scikit-learn | 1.7.2 exactly | training and running the models |
| streamlit | 1.50 or newer | the web interface |
| pandas, numpy, joblib | 2.0, 1.24 and 1.3 or newer | data handling and loading the models |
| altair | 5.0 or newer | charts in the app |
| matplotlib, tabulate | 3.7 and 0.9 or newer | the analysis report only |

scikit-learn is fixed at one version because the saved models need the version that made
them. To use another version, install it and run `python src/train.py` again.

No internet connection or account is needed once the packages are installed.

## Run it

```bash
python -m venv venv
venv\Scripts\activate            # Windows
source venv/bin/activate         # macOS or Linux
pip install -r requirements.txt
streamlit run app.py
```

The app opens at <http://localhost:8501>. The trained models are included. To train them again, run `python src/train.py`.

## What the prediction uses

Period marks, past class failures and absences. Weekly study time and extra school support
only shape the support plan. Personal and family details are not used, because they did not
improve accuracy when tested.

A better mark can never lower the probability, and more failures or absences can never
raise it. The tests check this.

## Results

Every student was predicted by a model that had not seen them (nested 5-fold
cross-validation).

| Subject | After | Pass or fail correct | If everyone was predicted to pass | Failing students put forward for support |
|---|---|---|---|---|
| Mathematics | First period | 84% | 67% | 118 of 130 (91%) |
| Mathematics | Second period | 89% | 67% | 123 of 130 (95%) |
| Portuguese | First period | 92% | 85% | 84 of 100 (84%) |
| Portuguese | Second period | 93% | 85% | 86 of 100 (86%) |

For each subject and point in the year, logistic regression and gradient boosting are
compared and the one with the more trustworthy probabilities (lowest log loss) is used.

## Class list format

One row per student, separated by commas or semicolons. The app has a template to download.

| Column | Meaning |
|---|---|
| `G1` | First-period mark, 0 to 20 |
| `G2` | Second-period mark, 0 to 20 (only needed after the second period) |
| `failures` | Past class failures, 0 to 3 (3 means three or more) |
| `absences` | Absences this year, 0 to 93 |
| `studytime` | Optional. 1 under 2 hours a week, 2 is 2 to 5, 3 is 5 to 10, 4 over 10 |
| `schoolsup` | Optional. Already receiving extra school support, `yes` or `no` |

## Project layout

```
app.py              the interface
src/config.py       pass mark, thresholds, inputs and labels
src/data.py         loads the data and checks uploaded class lists
src/support.py      verdicts, support rules and explanations
src/train.py        trains, tests and saves the models
src/eda.py          writes reports/eda.md and its figures
tests/test_app.py   run with: python tests/test_app.py
models/             4 trained models (subject and point in the year)
data/               the two source CSVs
reports/            metrics, analysis and generated charts
assets/             screenshots used in this README
```

To change when support is offered, edit the thresholds in `src/config.py`. To change the
support suggestions, edit `actions()` in `src/support.py`.

## Limits

- The models learned from two Portuguese schools in 2005-06. Check them against your own
  past results before relying on them.
- The dataset's final mark (G3) stands in for the final exam result.
- The support suggestions are simple rules, not evidence of what raises a mark.
- Some students who go on to fail are missed. Use the list alongside teachers' judgement,
  to offer help and never to hold a student back.

## Credit

Cortez, P. and Silva, A. (2008), *Using Data Mining to Predict Secondary School Student
Performance*. Data: <https://archive.ics.uci.edu/dataset/320/student+performance>.