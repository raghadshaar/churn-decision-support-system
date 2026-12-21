"""Churn Decision Support System - Flask app.

Run from the project root (the folder that has models/ and src/):
    python app.py
then open http://127.0.0.1:5000
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

from src.decision_tree import DecisionTreeScratch  # noqa: F401  (needed to load the saved tree)

BASE = Path(__file__).resolve().parent
bundle = joblib.load(BASE / "models" / "churn_models.joblib")
LOGREG = bundle["logreg"]          # Pipeline(StandardScaler, LogisticRegression)
TREE = bundle["tree"]              # our Gini decision tree (trained on unscaled data)
COLUMNS = bundle["columns"]        # 30 columns after get_dummies(drop_first=True)
THRESHOLD = bundle["threshold"]    # 0.3

# Position of the threshold tick on the gauge (semicircle, centre 100,100)
_angle = np.pi * (1 - THRESHOLD)
MARK = {"x1": round(100 + 68 * np.cos(_angle), 1), "y1": round(100 - 68 * np.sin(_angle), 1),
        "x2": round(100 + 92 * np.cos(_angle), 1), "y2": round(100 - 92 * np.sin(_angle), 1)}

app = Flask(__name__)

# ---------------------------------------------------------------- form fields
SECTIONS = {
    "Customer": {
        "gender": ["Female", "Male"],
        "SeniorCitizen": ["No", "Yes"],
        "Partner": ["No", "Yes"],
        "Dependents": ["No", "Yes"],
    },
    "Services": {
        "PhoneService": ["Yes", "No"],
        "MultipleLines": ["No", "Yes", "No phone service"],
        "InternetService": ["DSL", "Fiber optic", "No"],
        "OnlineSecurity": ["No", "Yes", "No internet service"],
        "OnlineBackup": ["No", "Yes", "No internet service"],
        "DeviceProtection": ["No", "Yes", "No internet service"],
        "TechSupport": ["No", "Yes", "No internet service"],
        "StreamingTV": ["No", "Yes", "No internet service"],
        "StreamingMovies": ["No", "Yes", "No internet service"],
    },
    "Contract & Billing": {
        "Contract": ["Month-to-month", "One year", "Two year"],
        "PaperlessBilling": ["Yes", "No"],
        "PaymentMethod": ["Electronic check", "Mailed check",
                          "Bank transfer (automatic)", "Credit card (automatic)"],
    },
}
SECTION_ICONS = {"Customer": "👤", "Services": "📡", "Contract & Billing": "🧾"}

NUMERIC = {  # name: (default, min, max, step)
    "tenure": (12, 0, 72, 1),
    "MonthlyCharges": (70.0, 18, 120, 0.05),
    "TotalCharges": (840.0, 0, 9000, 0.01),
}

LABELS = {
    "gender": "Gender", "SeniorCitizen": "Senior citizen", "Partner": "Has partner",
    "Dependents": "Has dependents", "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines", "InternetService": "Internet service",
    "OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection", "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies",
    "Contract": "Contract", "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method", "tenure": "Tenure (months)",
    "MonthlyCharges": "Monthly charges ($)", "TotalCharges": "Total charges ($)",
}

# field -> (parent field, parent value that locks it, locked value)
DEPENDS = {"MultipleLines": ("PhoneService", "No", "No phone service")}
for f in ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
          "TechSupport", "StreamingTV", "StreamingMovies"]:
    DEPENDS[f] = ("InternetService", "No", "No internet service")

# Ready-made customers for the demo
PRESETS = {
    "Loyal customer": {
        "gender": "Female", "SeniorCitizen": "No", "Partner": "Yes", "Dependents": "Yes",
        "PhoneService": "Yes", "MultipleLines": "Yes", "InternetService": "DSL",
        "OnlineSecurity": "Yes", "OnlineBackup": "Yes", "DeviceProtection": "Yes",
        "TechSupport": "Yes", "StreamingTV": "No", "StreamingMovies": "No",
        "Contract": "Two year", "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "tenure": 60, "MonthlyCharges": 75.0, "TotalCharges": 4500.0,
    },
    "Average customer": {
        "gender": "Male", "SeniorCitizen": "No", "Partner": "Yes", "Dependents": "No",
        "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "DSL",
        "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No",
        "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "No",
        "Contract": "One year", "PaperlessBilling": "Yes", "PaymentMethod": "Mailed check",
        "tenure": 24, "MonthlyCharges": 60.0, "TotalCharges": 1440.0,
    },
    "At-risk customer": {
        "gender": "Male", "SeniorCitizen": "Yes", "Partner": "No", "Dependents": "No",
        "PhoneService": "Yes", "MultipleLines": "Yes", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
        "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "Yes",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "tenure": 2, "MonthlyCharges": 100.0, "TotalCharges": 200.0,
    },
}

# Suggested retention action for a reason that increases risk
ACTIONS = {
    "Contract": "Offer a discount for switching to a 1- or 2-year contract.",
    "InternetService": "Check fiber service quality and offer a loyalty bundle.",
    "tenure": "New customer: schedule an onboarding call in the first months.",
    "PaymentMethod": "Encourage switching to automatic payment (card or bank).",
    "PaperlessBilling": "Send a clear monthly bill summary to avoid billing surprises.",
    "OnlineSecurity": "Offer a free trial of Online Security.",
    "TechSupport": "Offer a free trial of Tech Support.",
    "OnlineBackup": "Offer Online Backup as a free add-on.",
    "DeviceProtection": "Offer Device Protection at a reduced price.",
    "StreamingTV": "Bundle streaming services into a cheaper package.",
    "StreamingMovies": "Bundle streaming services into a cheaper package.",
    "MultipleLines": "Offer a multi-line family discount.",
    "SeniorCitizen": "Assign a dedicated support line for senior customers.",
    "Dependents": "Suggest a family plan.",
    "Partner": "Suggest a shared / family plan.",
    "MonthlyCharges": "Review the plan price against what the customer uses.",
    "TotalCharges": "Reward the customer's spending with loyalty credit.",
}

# Model results page: 5-fold CV and the 5 experiments (from notebooks/02_models.ipynb)
CV_RESULTS = [("Logistic Regression", 0.846, 0.013), ("Random Forest", 0.845, 0.011),
              ("SVM", 0.803, None)]
EXPERIMENTS = [
    ("Tree depth", "Best test F1 at depth 5-7, overfitting after 8.", "Use depth 5"),
    ("With / without TotalCharges", "Tree unchanged, LogReg F1 0.609 → 0.592 without it.", "Keep it"),
    ("Decision threshold", "At 0.3 LogReg recall rises to 0.754, F1 0.614.", "Use 0.3"),
    ("Feature scaling", "KNN F1 0.554 → 0.509 without scaling, tree unchanged.", "Scale for LogReg / KNN"),
    ("Drop weak features", "Dropping gender, PhoneService, MultipleLines: LogReg 0.609 → 0.587.", "Keep all features"),
]


# ---------------------------------------------------------------- helpers
def read_form(form):
    values = {}
    for fields in SECTIONS.values():
        for name, options in fields.items():
            v = form.get(name, options[0])
            values[name] = v if v in options else options[0]
    for name, (default, lo, hi, _) in NUMERIC.items():
        try:
            values[name] = max(float(form.get(name, default)), 0.0)
        except ValueError:
            values[name] = float(default)
    # Same rules the UI applies, checked again on the server
    for field, (parent, parent_val, locked) in DEPENDS.items():
        if values[parent] == parent_val:
            values[field] = locked
        elif values[field] == locked:
            values[field] = "No"
    if values["tenure"] == 0:
        values["TotalCharges"] = 0.0
    return values


def build_input(values):
    row = dict(values)
    row["SeniorCitizen"] = 1 if values["SeniorCitizen"] == "Yes" else 0
    df = pd.get_dummies(pd.DataFrame([row]))
    return df.reindex(columns=COLUMNS, fill_value=0).astype(float)


def explain(x, values):
    """Contribution of each original feature = sum of coef * scaled x of its columns."""
    scaler, model = LOGREG[0], LOGREG[-1]
    contrib = model.coef_[0] * scaler.transform(x.values)[0]
    by_feature = {}
    for col, c in zip(COLUMNS, contrib):
        feat = next((f for f in LABELS if col == f or col.startswith(f + "_")), col)
        by_feature[feat] = by_feature.get(feat, 0.0) + c
    items = []
    for feat, c in by_feature.items():
        val = values[feat]
        if feat == "tenure":
            shown = f"{int(val)} months"
        elif feat in ("MonthlyCharges", "TotalCharges"):
            shown = f"${val:,.2f}"
        else:
            shown = val
        items.append({"feature": feat, "label": LABELS[feat], "value": shown,
                      "impact": round(float(c), 3), "action": ACTIONS.get(feat)})
    up = sorted([i for i in items if i["impact"] > 0], key=lambda i: -i["impact"])[:3]
    down = sorted([i for i in items if i["impact"] < 0], key=lambda i: i["impact"])[:3]
    biggest = max([abs(i["impact"]) for i in up + down] or [1])
    for i in up + down:
        i["width"] = round(abs(i["impact"]) / biggest * 100)
    return up, down


def level_of(p):
    return "low" if p < 0.3 else "medium" if p < 0.6 else "high"


def predict(values):
    x = build_input(values)
    prob = float(LOGREG.predict_proba(x.values)[0, 1])
    tree_prob = float(TREE.predict_proba(x.values)[0])
    up, down = explain(x, values)
    churn = prob >= THRESHOLD
    tree_churn = tree_prob >= THRESHOLD
    return {
        "prob": round(prob * 100, 1),
        "tree_prob": round(tree_prob * 100, 1),
        "level": level_of(prob),
        "churn": churn,
        "agree": churn == tree_churn,
        "up": up,
        "down": down,
    }


# ---------------------------------------------------------------- routes
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        values = read_form(request.form)
        result = predict(values)
    else:
        values = read_form(PRESETS["Average customer"])
    return render_template(
        "index.html", sections=SECTIONS, icons=SECTION_ICONS, numeric=NUMERIC,
        labels=LABELS, depends=DEPENDS, presets=PRESETS, values=values,
        result=result, threshold=int(THRESHOLD * 100), mark=MARK, active="predict")


@app.route("/results")
def results():
    df = pd.read_csv(BASE / "models" / "model_results.csv")
    tables = {}
    for th in (0.5, 0.3):
        rows = df[np.isclose(df["Threshold"], th)].sort_values("F1", ascending=False)
        tables[th] = rows.to_dict("records")
    return render_template(
        "results.html", tables=tables, cv=CV_RESULTS, experiments=EXPERIMENTS,
        threshold=THRESHOLD, active="results")


if __name__ == "__main__":
    app.run(debug=True)
