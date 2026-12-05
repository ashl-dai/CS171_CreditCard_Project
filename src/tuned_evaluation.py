"""Tune and evaluate the credit-default models without using the test set.

Run from the project root:
    python src/tuned_evaluation.py --data data/cleaned_credit_default.csv

The script uses the training portion for cross-validated model selection and
threshold selection. The final test set is used once, after all choices are
complete.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)

from models import build_models
from preprocessing import load_cleaned_data


RANDOM_STATE = 42
SCORING = "roc_auc"


def parameter_grids() -> dict[str, dict[str, list]]:
    """Return small, reproducible grids appropriate for this dataset."""
    return {
        "logistic_regression": {
            "model__C": [0.1, 1.0, 10.0],
        },
        "random_forest": {
            "model__n_estimators": [200, 400],
            "model__max_depth": [None, 12],
            "model__min_samples_leaf": [1, 3],
        },
        "neural_network": {
            "model__hidden_layer_sizes": [(32,), (64, 32)],
            "model__alpha": [0.0001, 0.0005],
        },
    }


def choose_threshold(y_true: pd.Series, probabilities: np.ndarray) -> float:
    """Choose the threshold with the highest F1 score on out-of-fold data."""
    thresholds = np.arange(0.10, 0.91, 0.01)
    scores = [
        f1_score(y_true, probabilities >= threshold, zero_division=0)
        for threshold in thresholds
    ]
    return float(thresholds[int(np.argmax(scores))])


def evaluate(
    y_true: pd.Series, probabilities: np.ndarray, threshold: float
) -> dict[str, float | int]:
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "average_precision": average_precision_score(y_true, probabilities),
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to cleaned CSV")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    X, y = load_cleaned_data(args.data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    cv = StratifiedKFold(
        n_splits=args.folds, shuffle=True, random_state=RANDOM_STATE
    )
    output_dir = Path("results")
    model_dir = Path("models")
    output_dir.mkdir(exist_ok=True)
    model_dir.mkdir(exist_ok=True)

    rows = []
    cv_rows = []
    test_predictions = pd.DataFrame({"actual_default": y_test.to_numpy()})

    for name, base_model in build_models(X_train).items():
        search = GridSearchCV(
            estimator=base_model,
            param_grid=parameter_grids()[name],
            scoring=SCORING,
            cv=cv,
            n_jobs=-1,
            refit=True,
            return_train_score=False,
        )
        search.fit(X_train, y_train)
        best_model = search.best_estimator_

        cv_rows.append(
            {
                "model": name,
                "best_cv_roc_auc": search.best_score_,
                "best_parameters": str(search.best_params_),
            }
        )

        # Use out-of-fold probabilities from the selected configuration to
        # select the operating threshold without looking at the test set.
        oof_model = clone(best_model)
        oof_probabilities = cross_val_predict(
            oof_model,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        threshold = choose_threshold(y_train, oof_probabilities)

        test_probabilities = best_model.predict_proba(X_test)[:, 1]
        test_predictions[f"{name}_probability"] = test_probabilities
        rows.append({"model": name, **evaluate(y_test, test_probabilities, threshold)})

        joblib.dump(best_model, model_dir / f"{name}_tuned.joblib")
        permutation = permutation_importance(
            best_model,
            X_test,
            y_test,
            scoring=SCORING,
            n_repeats=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        pd.DataFrame(
            {
                "feature": X_test.columns,
                "importance_mean": permutation.importances_mean,
            }
        ).sort_values("importance_mean", ascending=False).to_csv(
            output_dir / f"{name}_tuned_permutation_importance.csv", index=False
        )

    pd.DataFrame(rows).set_index("model").to_csv(
        output_dir / "tuned_model_comparison.csv"
    )
    pd.DataFrame(cv_rows).to_csv(output_dir / "cross_validation_summary.csv", index=False)
    test_predictions.to_csv(output_dir / "tuned_test_predictions.csv", index=False)

    print("Tuned holdout results:")
    print(pd.DataFrame(rows).set_index("model").round(4).to_string())
    print(f"\nSaved results to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
