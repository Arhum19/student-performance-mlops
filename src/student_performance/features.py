"""Stage 5: column definitions, the two feature sets, and the preprocessing step."""
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

YES_NO = ["no", "yes"]
JOBS = ["at_home", "health", "other", "services", "teacher"]

# Allowed values, from the dataset's own description file (data/raw/student.txt).
CATEGORIES = {
    "school": ["GP", "MS"],
    "sex": ["F", "M"],
    "address": ["R", "U"],
    "famsize": ["GT3", "LE3"],
    "Pstatus": ["A", "T"],
    "Mjob": JOBS,
    "Fjob": JOBS,
    "reason": ["course", "home", "other", "reputation"],
    "guardian": ["father", "mother", "other"],
    "schoolsup": YES_NO,
    "famsup": YES_NO,
    "paid": YES_NO,
    "activities": YES_NO,
    "nursery": YES_NO,
    "higher": YES_NO,
    "internet": YES_NO,
    "romantic": YES_NO,
}
NUMERIC_RANGES = {
    "age": (15, 22),
    "Medu": (0, 4),
    "Fedu": (0, 4),
    "traveltime": (1, 4),
    "studytime": (1, 4),
    "failures": (0, 4),
    "famrel": (1, 5),
    "freetime": (1, 5),
    "goout": (1, 5),
    "Dalc": (1, 5),
    "Walc": (1, 5),
    "health": (1, 5),
    "absences": (0, 93),
    "G1": (0, 20),
    "G2": (0, 20),
    "G3": (0, 20),
}
ALL_COLUMNS = [*CATEGORIES, *NUMERIC_RANGES]

BACKGROUND = [c for c in ALL_COLUMNS if c not in ("G1", "G2", "G3")]
FEATURE_SETS = {
    "with_grades": BACKGROUND + ["G1", "G2"],  # set A: after two grading periods
    "early_warning": BACKGROUND,               # set B: before any grades exist
}


def build_preprocessor(columns: list[str]) -> ColumnTransformer:
    """One-hot encode text columns and scale numbers. Fitted inside the model
    pipeline, so it only ever learns from training folds (no leakage)."""
    categorical = [c for c in columns if c in CATEGORIES]
    numeric = [c for c in columns if c in NUMERIC_RANGES]
    return ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(
                    categories=[CATEGORIES[c] for c in categorical],
                    drop="if_binary",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                categorical,
            ),
            ("numeric", StandardScaler(), numeric),
        ]
    )
