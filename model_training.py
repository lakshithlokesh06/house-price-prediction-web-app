"""Train and persist the house price prediction model.

The saved model is a complete scikit-learn Pipeline, so future predictions get
the same missing-value handling and categorical encoding used during training.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "Housing 2.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "house_price_model.pkl"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.pkl"
METADATA_PATH = MODEL_DIR / "training_metadata.json"
RANDOM_STATE = 42


TARGET_CANDIDATES = ("price", "house_price", "saleprice", "sale_price")


def find_target_column(data: pd.DataFrame) -> str:
    """Find the house-price target column using common names."""
    normalized_columns = {column.lower().strip(): column for column in data.columns}

    for candidate in TARGET_CANDIDATES:
        if candidate in normalized_columns:
            return normalized_columns[candidate]

    raise ValueError(
        "Could not identify the target column. Expected one of: "
        f"{', '.join(TARGET_CANDIDATES)}"
    )


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Create preprocessing for numeric and categorical model features."""
    numeric_features = features.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = features.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )


def evaluate_model(model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    """Calculate regression metrics for a fitted model pipeline."""
    predictions = model.predict(x_test)
    mse = mean_squared_error(y_test, predictions)

    return {
        "r2_score": float(r2_score(y_test, predictions)),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mse)),
    }


def select_best_model(results: dict[str, dict[str, object]]) -> str:
    """Select the strongest model by R2, then MAE and RMSE as tie breakers."""
    return max(
        results,
        key=lambda name: (
            results[name]["metrics"]["r2_score"],
            -results[name]["metrics"]["mae"],
            -results[name]["metrics"]["rmse"],
        ),
    )


def train_models() -> tuple[str, dict[str, dict[str, object]], dict[str, object]]:
    """Load data, train candidate models, persist the best pipeline, and return metrics."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    data = pd.read_csv(DATASET_PATH)
    target_column = find_target_column(data)

    x = data.drop(columns=[target_column])
    y = data[target_column]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    results: dict[str, dict[str, object]] = {}

    for model_name, estimator in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(x)),
                ("model", estimator),
            ]
        )
        pipeline.fit(x_train, y_train)

        results[model_name] = {
            "pipeline": pipeline,
            "metrics": evaluate_model(pipeline, x_test, y_test),
        }

    best_model_name = select_best_model(results)
    best_pipeline = results[best_model_name]["pipeline"]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    joblib.dump(best_pipeline.named_steps["preprocessor"], PREPROCESSOR_PATH)

    metadata = {
        "dataset": str(DATASET_PATH.relative_to(BASE_DIR)),
        "rows": int(data.shape[0]),
        "columns": int(data.shape[1]),
        "column_names": data.columns.tolist(),
        "data_types": {column: str(dtype) for column, dtype in data.dtypes.items()},
        "missing_values": {
            column: int(count) for column, count in data.isna().sum().items()
        },
        "target_column": target_column,
        "feature_columns": x.columns.tolist(),
        "best_model": best_model_name,
        "metrics": {
            name: model_result["metrics"] for name, model_result in results.items()
        },
        "test_size": 0.2,
        "random_state": RANDOM_STATE,
    }

    with METADATA_PATH.open("w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2)

    return best_model_name, results, metadata


def main() -> None:
    """Run the complete training workflow and print a concise report."""
    best_model_name, results, metadata = train_models()

    print("Dataset profile")
    print(f"- Rows: {metadata['rows']}")
    print(f"- Columns: {metadata['columns']}")
    print(f"- Target column: {metadata['target_column']}")
    print(f"- Missing values: {sum(metadata['missing_values'].values())}")
    print("\nModel comparison")

    for model_name, model_result in results.items():
        metrics = model_result["metrics"]
        print(
            f"- {model_name}: "
            f"R2={metrics['r2_score']:.4f}, "
            f"MAE={metrics['mae']:.2f}, "
            f"RMSE={metrics['rmse']:.2f}"
        )

    print(f"\nSelected model: {best_model_name}")
    print(f"Saved model: {MODEL_PATH.relative_to(BASE_DIR)}")
    print(f"Saved preprocessor: {PREPROCESSOR_PATH.relative_to(BASE_DIR)}")
    print(f"Saved metadata: {METADATA_PATH.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()
