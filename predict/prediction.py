from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score,confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


class _OrdinalLightGBMClassifier(ClassifierMixin, BaseEstimator):
    """Cumulative-link ordinal model built from LightGBM binary classifiers."""

    def __init__(self, n_classes: int, random_state: int = 123):
        self.n_classes = n_classes
        self.random_state = random_state

    def fit(self, X, y):
        labels = np.asarray(y, dtype=int)
        if self.n_classes < 2:
            raise ValueError("順序尺度の目的変数には2水準以上が必要です。")
        if labels.ndim != 1 or np.any(labels < 0) or np.any(labels >= self.n_classes):
            raise ValueError("順序尺度の目的変数が指定された水準の範囲外です。")
        if np.unique(labels).size < 2:
            raise ValueError("学習データに目的変数の異なる水準が2つ以上必要です。")

        self.estimators_ = []
        for threshold in range(self.n_classes - 1):
            above_threshold = (labels > threshold).astype(int)
            if np.unique(above_threshold).size == 1:
                # A split can omit a rare class. Keep that threshold usable.
                self.estimators_.append(float(above_threshold[0]))
                continue

            estimator = LGBMClassifier(
                objective="binary",
                n_estimators=300,
                learning_rate=0.03,
                num_leaves=15,
                max_depth=5,
                min_child_samples=20,
                reg_lambda=1.0,
                random_state=self.random_state + threshold,
                n_jobs=1,
                verbosity=-1
            )
            estimator.fit(X, above_threshold)
            self.estimators_.append(estimator)

        self.classes_ = np.arange(self.n_classes)
        return self

    def _cumulative_probabilities(self, X):
        columns = []
        for estimator in self.estimators_:
            if isinstance(estimator, float):
                columns.append(np.full(X.shape[0], estimator, dtype=float))
            else:
                columns.append(estimator.predict_proba(X)[:, 1])

        cumulative = np.clip(np.column_stack(columns), 0.0, 1.0)
        return np.minimum.accumulate(cumulative, axis=1)

    def predict_proba(self, X):
        cumulative = self._cumulative_probabilities(X)
        probabilities = np.empty((X.shape[0], self.n_classes), dtype=float)
        probabilities[:, 0] = 1.0 - cumulative[:, 0]
        if self.n_classes > 2:
            probabilities[:, 1:-1] = cumulative[:, :-1] - cumulative[:, 1:]
        probabilities[:, -1] = cumulative[:, -1]
        probabilities = np.clip(probabilities, 0.0, 1.0)
        row_totals = probabilities.sum(axis=1, keepdims=True)
        return probabilities / np.maximum(row_totals, np.finfo(float).eps)

    def predict(self, X):
        return (self._cumulative_probabilities(X) > 0.5).sum(axis=1).astype(int)


class _ScoreMappedModel:
    """Expose an ordinal model's predicted class using configured output scores."""

    def __init__(self, model, scores: list[float]):
        self.model = model
        self.scores = np.asarray(scores, dtype=float)

    def predict(self, X):
        ranks = np.asarray(self.model.predict(X), dtype=int)
        return self.scores[ranks]


def _resolve_target(raw_y: pd.Series, target_scores: dict | None):
    if target_scores is None:
        return pd.to_numeric(raw_y, errors="raise"), None

    levels = list(target_scores)
    if len(levels) < 2:
        raise ValueError("target_scoresには2水準以上を指定してください。")

    scores = [float(target_scores[level]) for level in levels]
    if not np.isfinite(scores).all():
        raise ValueError("target_scoresには有限値を指定してください。")
    if any(left >= right for left, right in zip(scores, scores[1:])):
        raise ValueError("target_scoresは昇順にしてください。")

    level_to_rank = {level: rank for rank, level in enumerate(levels)}
    ranks = raw_y.map(level_to_rank)
    if ranks.isna().any():
        unknown = raw_y[ranks.isna()].unique().tolist()
        raise ValueError(f"target_scoresにない値があります: {unknown}")
    return ranks.astype(int), scores


def _build_preprocessor(
    feature_columns: list[str], categorical_columns: list[str]
) -> ColumnTransformer:
    numeric_columns = [
        column for column in feature_columns
        if column not in categorical_columns
    ]

    transformers = []
    if numeric_columns:
        transformers.append(("numeric", SimpleImputer(strategy="median"),numeric_columns))

    if categorical_columns:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    return ColumnTransformer(transformers=transformers)


def _fit_prediction_model(
    data: pd.DataFrame,
    *,
    target_column: str,
    feature_columns: list[str],
    categorical_columns: list[str] | None = None,
    target_scores: dict | None = None,
    random_state: int = 123
) -> dict:
    categorical_columns = categorical_columns or []

    if not feature_columns:
        raise ValueError("feature_columnsを1列以上指定してください。")
    if target_column in feature_columns:
        raise ValueError("目的変数を特徴量に含めることはできません。")
    if not set(categorical_columns).issubset(feature_columns):
        raise ValueError("categorical_columnsはfeature_columnsの部分集合にしてください。")

    required = set(feature_columns) | {target_column}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"CSVに必要な列がありません: {sorted(missing)}")

    X = data[feature_columns].copy()
    raw_y = data[target_column]
    if raw_y.isna().any():
        raise ValueError("目的変数に欠損があります。")

    y, ordinal_scores = _resolve_target(raw_y, target_scores)
    is_ordinal = ordinal_scores is not None

    if is_ordinal:
        predictor = _OrdinalLightGBMClassifier(n_classes=len(ordinal_scores), random_state=random_state)
    else:
        predictor = LGBMRegressor(
            objective="regression",
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=5,
            min_child_samples=20,
            reg_lambda=1.0,
            random_state=random_state,
            n_jobs=1
        )

    model = Pipeline([
        ("preprocess", _build_preprocessor(feature_columns, categorical_columns)),
        ("predictor", predictor)
    ])

    if len(data) < 2:
        raise ValueError("学習と評価に使うデータが2行以上必要です。")

    stratify = None
    if is_ordinal:
        counts = pd.Series(y).value_counts()
        test_rows = int(np.ceil(len(y) * 0.2))
        if counts.min() >= 2 and test_rows >= len(counts):
            stratify = y

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=random_state, stratify=stratify)

    model.fit(X_train, y_train)
    predicted = model.predict(X_test)

    importance = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=10,
        random_state=random_state,
        n_jobs=1
    )
    importance_rows = [
        {
            "feature": feature,
            "mae_increase_mean": float(mean),
            "mae_increase_std": float(std),
        }
        for feature, mean, std in zip(
            feature_columns,
            importance.importances_mean,
            importance.importances_std,
        )
    ]
    importance_rows.sort(key=lambda row: row["mae_increase_mean"], reverse=True)

    metrics = {
        "mae": float(mean_absolute_error(y_test, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predicted)))
    }
    if is_ordinal:
        metrics["accuracy"] = float(accuracy_score(y_test, predicted))
        metrics["metric_scale"] = "ordinal_level_steps"
        rank_labels = np.arange(len(ordinal_scores))
        matrix = confusion_matrix(
            y_test,
            predicted,
            labels=rank_labels,
        )
        ordinal_levels = list(target_scores)
        metrics["confusion_matrix"] = {
            "labels": ordinal_levels,
            "rows": "actual",
            "columns": "predicted",
            "matrix": matrix.astype(int).tolist(),
        }
        metrics["per_class_recall"] = [
            {
                "level": level,
                "score": float(score),
                "support": int(matrix[index].sum()),
                "recall": (
                    float(matrix[index, index] / matrix[index].sum())
                    if matrix[index].sum() > 0
                    else None
                ),
            }
            for index, (level, score) in enumerate(
                zip(ordinal_levels, ordinal_scores)
            )
        ]
    else:
        metrics["r2"] = float(r2_score(y_test, predicted))

    return {
        "model": model,
        "metrics": metrics,
        "feature_importance": importance_rows,
        "target_scores": ordinal_scores
    }


def fit_prediction_model(
    data: pd.DataFrame,
    *,
    target_column: str,
    feature_columns: list[str],
    categorical_columns: list[str] | None = None,
    target_scores: dict | None = None,
    random_state: int = 123
) -> dict:
    result = _fit_prediction_model(
        data,
        target_column=target_column,
        feature_columns=feature_columns,
        categorical_columns=categorical_columns,
        target_scores=target_scores,
        random_state=random_state
    )
    if result["target_scores"] is not None:
        result["model"] = _ScoreMappedModel(result["model"], result["target_scores"])
    return result


def train_prediction_model(
    data: pd.DataFrame,
    *,
    target_column: str,
    feature_columns: list[str],
    categorical_columns: list[str],
    model_path: str,
    target_scores: dict | None = None,
    random_state: int = 123
) -> dict:
    result = _fit_prediction_model(
        data,
        target_column=target_column,
        feature_columns=feature_columns,
        categorical_columns=categorical_columns,
        target_scores=target_scores,
        random_state=random_state
    )

    artifact = Path(model_path)
    artifact.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "format": "prediction-model-v2",
        "model": result["model"],
        "target_scores": result["target_scores"]
    }, artifact)

    return {
        "metrics": result["metrics"],
        "feature_importance": result["feature_importance"]
    }


def predict_with_model(
    data: pd.DataFrame,
    *,
    model_path: str,
    feature_columns: list[str]
) -> list[float]:
    missing = set(feature_columns) - set(data.columns)
    if missing:
        raise ValueError(f"CSVに必要な特徴量がありません: {sorted(missing)}")

    artifact = joblib.load(model_path)
    if isinstance(artifact, dict) and artifact.get("format") == "prediction-model-v2":
        model = artifact["model"]
        predicted = model.predict(data[feature_columns])
        scores = artifact["target_scores"]
        if scores is not None:
            predicted = np.asarray(scores, dtype=float)[np.asarray(predicted, dtype=int)]
    else:
        # Continue to support model files written before ordinal prediction.
        predicted = artifact.predict(data[feature_columns])

    return [float(value) for value in predicted]
