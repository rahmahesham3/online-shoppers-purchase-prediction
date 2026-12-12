"""Rebuild smote_artifacts.json from the dataset.

The numbers here are the ones the notebook prints, computed with the same
pipelines: scaler and SMOTE inside an imblearn Pipeline, 5-fold StratifiedKFold.
"""

import json
import sys

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, learning_curve, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

CATEGORICAL = ["Month", "VisitorType", "Weekend", "OperatingSystems", "Browser", "Region", "TrafficType"]
OUT = "smote_artifacts.json"
STAGE = sys.argv[1] if len(sys.argv) > 1 else "all"


def pipelines(numerical):
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=42)),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Decision Tree": Pipeline([
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=42)),
            ("model", DecisionTreeClassifier(max_depth=5, random_state=42)),
        ]),
        "Naive Bayes": Pipeline([
            ("scaler", ColumnTransformer([("numerical", StandardScaler(), numerical)])),
            ("smote", SMOTE(random_state=42)),
            ("model", GaussianNB()),
        ]),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=42)),
            ("model", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=42)),
            ("model", SVC(kernel="rbf", random_state=42)),
        ]),
    }


def load():
    df = pd.read_csv("online_shoppers_intention.csv").drop_duplicates().reset_index(drop=True)
    numerical = [c for c in df.drop(columns=CATEGORICAL + ["Revenue"]).columns]
    encoded = pd.get_dummies(df, columns=CATEGORICAL, drop_first=True)
    X = encoded.drop("Revenue", axis=1)
    y = encoded["Revenue"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return df, numerical, X, y, X_train, X_test, y_train, y_test


def main():
    df, numerical, X, y, X_train, X_test, y_train, y_test = load()
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = pipelines(numerical)

    try:
        art = json.load(open(OUT))
    except FileNotFoundError:
        art = {}

    if STAGE in ("all", "metrics"):
        art["counts"] = {
            "train_before": {str(k): int(v) for k, v in y_train.value_counts().items()},
            "train_after": {str(k): int(v) for k, v in SMOTE(random_state=42).fit_resample(X_train, y_train)[1].value_counts().items()},
            "test_rows": int(len(y_test)),
            "test_purchases": int((y_test == 1).sum()),
            "baseline": float((y_test == 0).mean()),
        }
        smote_metrics = {}
        for name, model in models.items():
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            smote_metrics[name] = {
                "accuracy": float(accuracy_score(y_test, pred)),
                "precision_1": float(precision_score(y_test, pred)),
                "recall_1": float(recall_score(y_test, pred)),
                "f1_1": float(f1_score(y_test, pred)),
                "precision_0": float(precision_score(y_test, pred, pos_label=0)),
                "recall_0": float(recall_score(y_test, pred, pos_label=0)),
                "f1_0": float(f1_score(y_test, pred, pos_label=0)),
            }
        art["smote_metrics"] = smote_metrics
        json.dump(art, open(OUT, "w"), indent=1)
        print("metrics done", {k: round(v["accuracy"], 3) for k, v in smote_metrics.items()}, flush=True)

    if STAGE in ("all", "curves"):
        curves = art.get("curves", {})
        for metric in ["accuracy", "f1", "recall"]:
            curves.setdefault(metric, {})
            for name, model in models.items():
                if name in curves[metric]:
                    continue
                sizes, train_scores, val_scores = learning_curve(
                    model, X_train, y_train, cv=kfold, scoring=metric,
                    train_sizes=np.linspace(0.1, 1.0, 5), n_jobs=-1,
                )
                curves[metric][name] = {
                    "sizes": [int(s) for s in sizes],
                    "train": [float(v) for v in train_scores.mean(axis=1)],
                    "val": [float(v) for v in val_scores.mean(axis=1)],
                }
                art["curves"] = curves
                json.dump(art, open(OUT, "w"), indent=1)
                print(f"{metric} {name} done", flush=True)

    if STAGE in ("all", "boundaries"):
        boundaries = {}
        for name, model in models.items():
            if name not in ("KNN", "SVM"):
                continue
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("smote", SMOTE(random_state=42)),
                ("pca", PCA(n_components=2, random_state=42)),
                ("model", KNeighborsClassifier(n_neighbors=5) if name == "KNN" else SVC(kernel="rbf", random_state=42)),
            ])
            pipe.fit(X_train, y_train)
            pca = pipe.named_steps["pca"]
            points = pca.transform(pipe.named_steps["scaler"].transform(X_train))
            x_min, x_max = np.percentile(points[:, 0], [1, 99])
            y_min, y_max = np.percentile(points[:, 1], [1, 99])
            xx, yy = np.meshgrid(np.linspace(x_min - 1, x_max + 1, 120), np.linspace(y_min - 1, y_max + 1, 120))
            z = pipe.named_steps["model"].predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
            sample = np.random.RandomState(42).choice(len(points), size=min(1500, len(points)), replace=False)
            boundaries[name] = {
                "xx": [float(v) for v in xx[0]],
                "yy": [float(v) for v in yy[:, 0]],
                "z": z.astype(int).tolist(),
                "x": [float(v) for v in points[sample, 0]],
                "y": [float(v) for v in points[sample, 1]],
                "labels": [int(v) for v in y_train.to_numpy()[sample]],
                "accuracy_2d": float(accuracy_score(y_test, pipe.predict(X_test))),
                "explained": [float(v) for v in pca.explained_variance_ratio_],
            }
            print("boundary", name, round(boundaries[name]["accuracy_2d"], 3), flush=True)
        art["boundaries"] = boundaries
        json.dump(art, open(OUT, "w"), indent=1)

    print("saved", OUT)


if __name__ == "__main__":
    main()
