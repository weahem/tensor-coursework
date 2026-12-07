import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from dataset import DEFAULT_DATA, feature_frame
from student_schema import CATEGORICAL_FEATURES, FEATURES, NUMERICAL_FEATURES, RISK_THRESHOLD


SEED = 42
TARGET = "Dropout"


def train(data_path: Path, artifact_dir: Path, report_dir: Path) -> dict:
    raw = pd.read_csv(data_path)
    data = raw.dropna(subset=[TARGET])
    if set(data[TARGET].unique()) != {0, 1}:
        raise ValueError("The dropout column must contain both binary classes (0 and 1).")

    X_train, X_test, y_train, y_test = train_test_split(
        feature_frame(data), data[TARGET], test_size=0.2,
        stratify=data[TARGET], random_state=SEED,
    )
    preprocess = ColumnTransformer([
        # CGPA is retained for reporting but almost duplicates Semester_GPA in the training cohort.
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         [column for column in NUMERICAL_FEATURES if column != "CGPA"]),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         list(CATEGORICAL_FEATURES)),
    ])
    classifiers = {
        "prior_baseline": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(),
        "random_forest": RandomForestClassifier(
            n_estimators=150, min_samples_leaf=20, random_state=SEED, n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=120, max_leaf_nodes=15, random_state=SEED,
        ),
    }
    candidates = {name: make_pipeline(preprocess, classifier)
                  for name, classifier in classifiers.items()}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = {
        name: float(cross_val_score(model, X_train, y_train, cv=cv,
                                    scoring="average_precision").mean())
        for name, model in candidates.items()
    }
    model_name = max(cv_scores, key=cv_scores.__getitem__)
    model = candidates[model_name].fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = probabilities > RISK_THRESHOLD

    training_data = X_train.assign(Dropout=y_train)
    correlation = training_data.corr(numeric_only=True)
    importance = permutation_importance(
        model, X_test, y_test, scoring="average_precision",
        n_repeats=8, random_state=SEED,
    )
    feature_importance = pd.DataFrame({
        "pearson_with_dropout_on_train": correlation[TARGET].reindex(FEATURES),
        "average_precision_decrease_on_test": importance.importances_mean,
    }).sort_values("average_precision_decrease_on_test", ascending=False)

    report = {
        "rows": len(raw),
        "missing_by_column": {key: int(value) for key, value in raw.isna().sum().items()},
        "rows_dropped": len(raw) - len(data),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "positive_rate": float(data[TARGET].mean()),
        "seed": SEED,
        "cv_average_precision": cv_scores,
        "selected_model": model_name,
        "threshold": RISK_THRESHOLD,
        "test": {
            "average_precision": average_precision_score(y_test, probabilities),
            "roc_auc": roc_auc_score(y_test, probabilities),
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        },
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    correlation.to_csv(report_dir / "correlation.csv", float_format="%.6f")
    feature_importance.to_csv(
        report_dir / "feature_importance.csv", index_label="feature", float_format="%.6f",
    )
    (report_dir / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8",
    )
    artifact_dir.mkdir(parents=True, exist_ok=True)
    reference = {
        column: X_train[column].mode().iloc[0] if column in CATEGORICAL_FEATURES
        else float(X_train[column].median())
        for column in FEATURES if column != "CGPA"
    }
    joblib.dump({"model": model, "reference": reference},
                artifact_dir / "model_v3.joblib", compress=3)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the synthetic dropout demo model.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()
    print(json.dumps(train(args.data, args.artifacts, args.reports), indent=2))
