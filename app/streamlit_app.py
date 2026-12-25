"""Web page for teachers. It only talks to the API; it never loads the model itself."""
import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

LABELS = {
    "G1": "Grade, period 1 (G1)", "G2": "Grade, period 2 (G2)", "absences": "Absences",
    "studytime": "Weekly study time", "failures": "Past class failures", "higher": "Wants higher education",
    "school": "School", "sex": "Sex", "age": "Age", "address": "Home area", "famsize": "Family size",
    "Pstatus": "Parents live", "Medu": "Mother's education", "Fedu": "Father's education",
    "Mjob": "Mother's job", "Fjob": "Father's job", "reason": "Reason for choosing school",
    "guardian": "Guardian", "traveltime": "Travel time to school", "schoolsup": "Extra school support",
    "famsup": "Family study support", "paid": "Extra paid classes", "activities": "Extra-curricular activities",
    "nursery": "Attended nursery", "internet": "Internet at home", "romantic": "In a relationship",
    "famrel": "Family relationship quality", "freetime": "Free time", "goout": "Goes out with friends",
    "Dalc": "Workday alcohol use", "Walc": "Weekend alcohol use", "health": "Health",
}
EDUCATION = {0: "None", 1: "Primary (4th grade)", 2: "5th to 9th grade", 3: "Secondary", 4: "Higher education"}
JOBS = {"other": "Other", "services": "Civil services", "at_home": "At home", "teacher": "Teacher", "health": "Health care"}
CHOICES = {
    "studytime": {1: "Under 2 hours", 2: "2 to 5 hours", 3: "5 to 10 hours", 4: "Over 10 hours"},
    "traveltime": {1: "Under 15 min", 2: "15 to 30 min", 3: "30 min to 1 hour", 4: "Over 1 hour"},
    "school": {"GP": "Gabriel Pereira", "MS": "Mousinho da Silveira"},
    "sex": {"F": "Female", "M": "Male"},
    "address": {"U": "Urban", "R": "Rural"},
    "famsize": {"GT3": "More than 3", "LE3": "3 or fewer"},
    "Pstatus": {"T": "Together", "A": "Apart"},
    "Medu": EDUCATION, "Fedu": EDUCATION, "Mjob": JOBS, "Fjob": JOBS,
    "reason": {"course": "Course", "home": "Close to home", "reputation": "Reputation", "other": "Other"},
    "guardian": {"mother": "Mother", "father": "Father", "other": "Other"},
}
YES_NO = {"yes": "Yes", "no": "No"}
MODEL_NAMES = {"gradient_boosting": "Gradient Boosting", "random_forest": "Random Forest", "linear_regression": "Linear Regression"}


def choice(column, default):
    options = CHOICES.get(column, YES_NO)
    keys = list(options)
    return st.selectbox(LABELS[column], keys, index=keys.index(default), format_func=options.get, key=column)


def scale(column, default):
    return st.slider(LABELS[column], 1, 5, default, key=column, help="1 = very low, 5 = very high")


def readable(column, value):
    options = CHOICES.get(column, YES_NO if value in ("yes", "no") else {})
    return options.get(value, value)


def call_api(student):
    """Return (result, None) or (None, message a teacher can understand)."""
    try:
        response = requests.post(f"{API_URL}/predict", json=student, timeout=15)
    except requests.RequestException:
        return None, "The prediction service is not reachable. Check that it is running, then try again."
    if response.status_code == 422:
        problems = response.json().get("problems", [])
        return None, "Please correct: " + "; ".join(f"{LABELS.get(p['field'], p['field'])}: {p['problem']}" for p in problems)
    if not response.ok:
        return None, "The prediction service had a problem. Please try again."
    return response.json(), None


def show_result(result):
    st.metric("Predicted final grade (G3)", f"{result['predicted_grade']:.1f} / 20")
    if result["at_risk"]:
        st.error(f"**At risk:** the predicted grade is below the pass mark of {result['pass_mark']}.", icon="⚠️")
    else:
        st.success(f"**On track:** the predicted grade meets the pass mark of {result['pass_mark']}.", icon="✅")
    if result["feature_set"] == "early_warning":
        st.warning(
            "Early estimate without period grades. In testing this model missed most at-risk students, "
            "so an 'on track' result here is weak evidence.", icon="ℹ️",
        )

    st.subheader("Main factors behind this result")
    if result["factors"]:
        data = pd.DataFrame(
            {
                "Factor": f"{LABELS[f['factor']]}: {readable(f['factor'], f['value'])}",
                "Effect": f["effect"],
                "Text": f"{f['effect']:+.2f}",
                "Direction": "Raises grade" if f["effect"] > 0 else "Lowers grade",
            }
            for f in result["factors"]
        )
        reach = max(data["Effect"].abs().max() * 1.35, 0.1)
        base = alt.Chart(data).encode(
            y=alt.Y("Factor:N", sort=None, title=None, axis=alt.Axis(labelLimit=230)),
            x=alt.X("Effect:Q", title="Grade points compared with a typical student", scale=alt.Scale(domain=[-reach, reach])),
        )
        bars = base.mark_bar(size=16, cornerRadiusEnd=4).encode(
            color=alt.Color(
                "Direction:N", title=None, legend=alt.Legend(orient="top"),
                scale=alt.Scale(domain=["Raises grade", "Lowers grade"], range=["#257de0", "#ec4647"]),
            ),
            tooltip=["Factor", "Text", "Direction"],
        )
        up = base.transform_filter("datum.Effect > 0").mark_text(align="left", dx=5, color="#191919").encode(text="Text")
        down = base.transform_filter("datum.Effect < 0").mark_text(align="right", dx=-5, color="#191919").encode(text="Text")
        st.altair_chart((bars + up + down).properties(height=alt.Step(34)), width="stretch")
    else:
        st.write("This student matches the typical student, so no single factor stands out.")

    st.caption(
        f"Model: {MODEL_NAMES.get(result['model_name'], result['model_name'])}, version {result['model_version']}, "
        f"trained {result['trained_at'][:10]}. Factors show what the model learned, not proven causes."
    )


st.set_page_config(page_title="Student Grade Predictor", page_icon="🎓", layout="wide")
st.title("Student Grade Predictor")
st.write("Estimate a student's final grade early enough to offer help.")

left, right = st.columns(2, gap="large")
with left:
    has_grades = st.radio(
        "Are the period grades available?", [True, False], horizontal=True,
        format_func=lambda v: "Yes, G1 and G2" if v else "Not yet (early warning)",
    )
    with st.form("student"):
        st.subheader("Student details")
        student = {}
        a, b = st.columns(2)
        if has_grades:
            with a:
                student["G1"] = st.number_input(LABELS["G1"], 0, 20, 11)
            with b:
                student["G2"] = st.number_input(LABELS["G2"], 0, 20, 11)
        with a:
            student["absences"] = st.number_input(LABELS["absences"], 0, 93, 2)
            student["failures"] = st.number_input(LABELS["failures"], 0, 4, 0, help="Use 4 for four or more")
        with b:
            student["studytime"] = choice("studytime", 2)
            student["higher"] = choice("higher", "yes")
        with st.expander("More details (family, social, school)"):
            c, d = st.columns(2)
            with c:
                student["age"] = st.number_input(LABELS["age"], 15, 22, 17)
                for column, default in (("school", "GP"), ("Medu", 2), ("Mjob", "other"), ("guardian", "mother"),
                                        ("famsize", "GT3"), ("traveltime", 1), ("schoolsup", "no"), ("paid", "no"),
                                        ("nursery", "yes"), ("romantic", "no")):
                    student[column] = choice(column, default)
                for column, default in (("famrel", 4), ("goout", 3), ("Walc", 2)):
                    student[column] = scale(column, default)
            with d:
                for column, default in (("sex", "F"), ("address", "U"), ("Fedu", 2), ("Fjob", "other"), ("reason", "course"),
                                        ("Pstatus", "T"), ("famsup", "yes"), ("activities", "no"), ("internet", "yes")):
                    student[column] = choice(column, default)
                for column, default in (("freetime", 3), ("Dalc", 1), ("health", 4)):
                    student[column] = scale(column, default)
        submitted = st.form_submit_button("Predict", type="primary", width="stretch")

with right:
    st.subheader("Result")
    if submitted:
        with st.spinner("Predicting..."):
            prediction, problem = call_api(student)
        if problem:
            st.error(problem)
        else:
            show_result(prediction)
    else:
        st.info("Fill in the student's details and press Predict.")

st.divider()
st.caption(
    "A proof of concept trained on 519 students from two Portuguese schools (Cortez, 2008, CC BY 4.0). "
    "Use it to decide who to talk to first, never to make a decision about a student on its own."
)
