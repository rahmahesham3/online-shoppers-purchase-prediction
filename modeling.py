"""Training pipeline for the online shoppers classification.

Every step mirrors the notebook cell for cell, so the numbers the app shows are
exactly the numbers the notebook prints. Nothing here re-interprets or
"improves" the original analysis.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

HERE = os.path.dirname(os.path.abspath(__file__))

SHOPPERS_CSV = "online_shoppers_intention.csv"

SHOPPERS_CATEGORICAL = [
    "Month",
    "VisitorType",
    "Weekend",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
]
MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def data_path(filename: str) -> str | None:
    """Find a data file next to the app, in ./data, or in the downloads folder."""
    for candidate in (
        os.path.join(HERE, filename),
        os.path.join(HERE, "data", filename),
        os.path.join("/downloads", filename),
    ):
        if os.path.exists(candidate):
            return candidate
    return None


# --------------------------------------------------------------------------
# Project 1: online shoppers (5 classifiers)
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def shoppers_results() -> dict:
    path = data_path(SHOPPERS_CSV)
    if path is None:
        raise FileNotFoundError(SHOPPERS_CSV)

    df = pd.read_csv(path)
    rows_raw = len(df)
    duplicates = int(df.duplicated().sum())
    if duplicates > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    numerical_features = [
        c for c in df.drop(columns=SHOPPERS_CATEGORICAL + ["Revenue"]).columns
    ]

    df_encoded = pd.get_dummies(df, columns=SHOPPERS_CATEGORICAL, drop_first=True)
    X = df_encoded.drop("Revenue", axis=1)
    y = df_encoded["Revenue"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns, index=X_test.index
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Naive Bayes": GaussianNB(),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(kernel="rbf", random_state=42),
    }

    results: dict[str, dict] = {}
    for name, model in models.items():
        if name == "Naive Bayes":
            # Gaussian Naive Bayes sees only the continuous columns.
            model.fit(X_train_scaled[numerical_features], y_train)
            pred = model.predict(X_test_scaled[numerical_features])
        else:
            model.fit(X_train_scaled, y_train)
            pred = model.predict(X_test_scaled)

        results[name] = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred)),
            "recall": float(recall_score(y_test, pred)),
            "f1": float(f1_score(y_test, pred)),
            "confusion": confusion_matrix(y_test, pred).tolist(),
        }

    importances = (
        pd.Series(
            models["Decision Tree"].feature_importances_, index=X.columns
        )
        .sort_values(ascending=False)
        .head(10)
    )

    baseline = float((y_test == 0).mean())

    eda = df[
        [
            "PageValues",
            "ExitRates",
            "BounceRates",
            "Administrative",
            "ProductRelated",
            "ProductRelated_Duration",
            "Month",
            "VisitorType",
            "Weekend",
            "Revenue",
        ]
    ].copy()

    return {
        "rows_raw": rows_raw,
        "duplicates": duplicates,
        "rows": len(df),
        "columns": df.shape[1],
        "encoded_columns": X.shape[1],
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "purchase_rate": float(y.mean()),
        "baseline": baseline,
        "models": results,
        "importances": importances.to_dict(),
        "month_order": MONTH_ORDER,
        "numerical_features": numerical_features,
        "eda": eda,
        "test_counts": {"no_purchase": int((y_test == 0).sum()), "purchase": int((y_test == 1).sum())},
    }


