from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "house_price_model.pkl"
PREPROCESSOR_PATH = BASE_DIR / "model" / "preprocessor.pkl"
METADATA_PATH = BASE_DIR / "model" / "training_metadata.json"


NUMERIC_FIELDS = {
    "area": {"label": "Area", "type": float, "min": 1, "suffix": "sq ft"},
    "bedrooms": {"label": "Bedrooms", "type": int, "min": 1, "suffix": "rooms"},
    "bathrooms": {"label": "Bathrooms", "type": int, "min": 1, "suffix": "rooms"},
    "stories": {"label": "Stories", "type": int, "min": 1, "suffix": "levels"},
    "parking": {"label": "Parking", "type": int, "min": 0, "suffix": "spaces"},
}

CATEGORICAL_FIELDS = {
    "mainroad": {
        "label": "Main Road Access",
        "options": [("yes", "Yes"), ("no", "No")],
    },
    "guestroom": {
        "label": "Guest Room",
        "options": [("yes", "Yes"), ("no", "No")],
    },
    "basement": {
        "label": "Basement",
        "options": [("yes", "Yes"), ("no", "No")],
    },
    "hotwaterheating": {
        "label": "Hot Water Heating",
        "options": [("yes", "Yes"), ("no", "No")],
    },
    "airconditioning": {
        "label": "Air Conditioning",
        "options": [("yes", "Yes"), ("no", "No")],
    },
    "prefarea": {
        "label": "Preferred Area",
        "options": [("yes", "Yes"), ("no", "No")],
    },
    "furnishingstatus": {
        "label": "Furnishing Status",
        "options": [
            ("furnished", "Furnished"),
            ("semi-furnished", "Semi-furnished"),
            ("unfurnished", "Unfurnished"),
        ],
    },
}


def load_artifacts() -> tuple[Any, Any, dict[str, Any]]:
    """Load the trained prediction artifacts at application startup."""
    missing_paths = [
        path for path in (MODEL_PATH, PREPROCESSOR_PATH, METADATA_PATH) if not path.exists()
    ]
    if missing_paths:
        missing = ", ".join(str(path.relative_to(BASE_DIR)) for path in missing_paths)
        raise FileNotFoundError(f"Missing model artifact(s): {missing}")

    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    with METADATA_PATH.open("r", encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)

    return model, preprocessor, metadata


model, preprocessor, metadata = load_artifacts()
app = Flask(__name__)


def build_field_groups() -> dict[str, list[dict[str, Any]]]:
    """Build ordered form field metadata from the trained feature list."""
    numeric_fields = []
    categorical_fields = []

    for field_name in metadata["feature_columns"]:
        if field_name in NUMERIC_FIELDS:
            numeric_fields.append({"name": field_name, **NUMERIC_FIELDS[field_name]})
        elif field_name in CATEGORICAL_FIELDS:
            categorical_fields.append(
                {"name": field_name, **CATEGORICAL_FIELDS[field_name]}
            )

    return {"numeric": numeric_fields, "categorical": categorical_fields}


FIELD_GROUPS = build_field_groups()


def validate_form(form_data: dict[str, str]) -> tuple[dict[str, Any], dict[str, str]]:
    """Validate and normalize submitted form data for model prediction."""
    cleaned: dict[str, Any] = {}
    errors: dict[str, str] = {}

    for field_name, config in NUMERIC_FIELDS.items():
        raw_value = form_data.get(field_name, "").strip()

        if not raw_value:
            errors[field_name] = f"{config['label']} is required."
            continue

        try:
            value = config["type"](raw_value)
        except ValueError:
            errors[field_name] = f"{config['label']} must be a valid number."
            continue

        if value < config["min"]:
            errors[field_name] = (
                f"{config['label']} must be at least {config['min']}."
            )
            continue

        cleaned[field_name] = value

    for field_name, config in CATEGORICAL_FIELDS.items():
        raw_value = form_data.get(field_name, "").strip()
        allowed_values = {value for value, _ in config["options"]}

        if raw_value not in allowed_values:
            errors[field_name] = f"Choose a valid {config['label']} option."
            continue

        cleaned[field_name] = raw_value

    return cleaned, errors


def format_currency(amount: float) -> str:
    """Format model output as a clean rupee amount."""
    return f"Rs. {amount:,.0f}"


def predict_price(input_frame: pd.DataFrame) -> float:
    """Predict with the saved preprocessing workflow."""
    if hasattr(model, "named_steps") and "preprocessor" in model.named_steps:
        return float(model.predict(input_frame)[0])

    transformed_input = preprocessor.transform(input_frame)
    return float(model.predict(transformed_input)[0])


def build_display_details(cleaned_data: dict[str, Any]) -> list[dict[str, str]]:
    """Create user-friendly labels and values for the result page."""
    details = []

    for field_name in metadata["feature_columns"]:
        if field_name in NUMERIC_FIELDS:
            config = NUMERIC_FIELDS[field_name]
            value = cleaned_data[field_name]
            formatted_value = f"{value:,.0f} {config['suffix']}"
        else:
            config = CATEGORICAL_FIELDS[field_name]
            option_labels = dict(config["options"])
            formatted_value = option_labels[cleaned_data[field_name]]

        details.append({"label": config["label"], "value": formatted_value})

    return details


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        field_groups=FIELD_GROUPS,
        form_data={},
        errors={},
        metadata=metadata,
    )


@app.route("/predict", methods=["POST"])
def predict():
    form_data = {key: value for key, value in request.form.items()}
    cleaned_data, errors = validate_form(form_data)

    if errors:
        return (
            render_template(
                "index.html",
                field_groups=FIELD_GROUPS,
                form_data=form_data,
                errors=errors,
                metadata=metadata,
            ),
            400,
        )

    input_frame = pd.DataFrame(
        [{column: cleaned_data[column] for column in metadata["feature_columns"]}]
    )
    predicted_price = predict_price(input_frame)

    return render_template(
        "result.html",
        predicted_price=format_currency(predicted_price),
        raw_prediction=round(predicted_price, 2),
        details=build_display_details(cleaned_data),
        metadata=metadata,
    )


if __name__ == "__main__":
    app.run(debug=False)
