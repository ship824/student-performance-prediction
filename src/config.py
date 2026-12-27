"""Central configuration: paths, checkpoints, thresholds and labels."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"

for _d in (MODEL_DIR, REPORT_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SUBJECTS = {"math": "student-mat.csv", "portuguese": "student-por.csv"}

PASS_MARK = 10          # Portuguese 0-20 scale: 10 and above is a pass
GRADE_MAX = 20
TARGET_GRADE = "G3"     # final mark
TARGET_PASS = "passed"

# Below PASS_THRESHOLD the prediction is "fail". Students below SUPPORT_THRESHOLD are put
# forward for support even if a pass is more likely than not, because missing a student
# who goes on to fail is worse than offering help to one who would have passed.
PASS_THRESHOLD = 0.50
SUPPORT_THRESHOLD = 0.75

# The two moments in the year when a prediction can be made, and what is known by then.
CHECKPOINTS = {
    "period1": {
        "label": "After the first period",
        "blurb": "Uses the first-period mark. Less certain, but leaves the most time to help.",
        "features": ["G1", "failures", "absences"],
        "marks": ["G1"],
    },
    "period2": {
        "label": "After the second period",
        "blurb": "Uses both period marks. The most accurate prediction before the final exam.",
        "features": ["G1", "G2", "failures", "absences"],
        "marks": ["G1", "G2"],
    },
}

# Direction each input is allowed to push the pass probability: a better mark can never
# lower it, and more failures or absences can never raise it.
DIRECTION = {"G1": 1, "G2": 1, "failures": -1, "absences": -1}

# Used to choose support actions. The models never see these.
SUPPORT_INPUTS = ["studytime", "schoolsup"]

# Allowed range of every number a user can enter.
RANGES = {"G1": (0, 20), "G2": (0, 20), "failures": (0, 3), "absences": (0, 93),
          "studytime": (1, 4)}

# When a support action is suggested.
CLOSE_TO_PASS_MARK = 12     # marks from 10 up to here are a narrow pass
FALLING_MARKS = 2           # drop between periods that counts as a decline
HIGH_ABSENCES = 10

LABELS = {
    "G1": "First-period mark",
    "G2": "Second-period mark",
    "failures": "Past class failures",
    "absences": "Absences this year",
    "studytime": "Weekly study time",
    "schoolsup": "Extra school support",
}

STUDYTIME_LABELS = {1: "Under 2 hours", 2: "2 to 5 hours", 3: "5 to 10 hours", 4: "Over 10 hours"}

# Factors on the data explorer page. Most are for looking at only, not model inputs.
EXPLORE_FACTORS = {
    "failures": "Past class failures",
    "studytime": "Weekly study time (1 under 2h, 2 2-5h, 3 5-10h, 4 over 10h)",
    "schoolsup": "Extra school support",
    "famsup": "Family educational support",
    "paid": "Extra paid classes in this subject",
    "higher": "Wants to go to higher education",
    "internet": "Internet access at home",
    "activities": "Extra-curricular activities",
    "goout": "Going out with friends (1 very low to 5 very high)",
    "romantic": "In a romantic relationship",
    "sex": "Sex",
    "address": "Home address (U urban, R rural)",
    "Medu": "Mother's education (0 none to 4 higher)",
    "Fedu": "Father's education (0 none to 4 higher)",
    "Dalc": "Workday alcohol (1 very low to 5 very high)",
}

EXPLORE_NUMERIC = ["G1", "G2", "failures", "absences", "studytime", "age", "Medu", "Fedu",
                   "traveltime", "famrel", "freetime", "goout", "Dalc", "Walc", "health"]
