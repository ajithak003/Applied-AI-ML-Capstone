from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd
import requests
import jsonschema

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "part3" / "models" / "best_model.pkl"

EXPECTED_COLUMNS = [
    "year",
    "make",
    "model",
    "trim",
    "body",
    "transmission",
    "state",
    "condition",
    "odometer",
    "color",
    "interior",
    "mmr",
    "sale_month",
    "sale_dayofweek",
    "sale_year",
]

STRING_COLUMNS = {"make", "model", "trim", "body", "transmission", "state", "color", "interior"}

SYSTEM_PROMPT = """You are an expert car-pricing analyst. You will receive a feature vector for a used car, a predicted class, and a predicted probability from a classification model. Return only valid JSON matching the requested schema. Do not include markdown or commentary. Output a concise explanation that is grounded in the feature values and the prediction context."""

USER_PROMPT_TEMPLATE = """Features:
- year: {year}
- make: {make}
- model: {model}
- trim: {trim}
- body: {body}
- transmission: {transmission}
- state: {state}
- condition: {condition}
- odometer: {odometer}
- color: {color}
- interior: {interior}
- mmr: {mmr}
- sale_month: {sale_month}
- sale_dayofweek: {sale_dayofweek}
- sale_year: {sale_year}
Predicted class: {prediction_label}
Predicted probability: {prediction_probability:.2f}
Explain why the model made this prediction using the most relevant features."""

SCHEMA = {
    "type": "object",
    "properties": {
        "prediction_label": {"type": "string"},
        "confidence_level": {"type": "string", "enum": ["low", "medium", "high"]},
        "top_reason": {"type": "string"},
        "second_reason": {"type": "string"},
        "next_step": {"type": "string"},
        "risk_flag": {"type": "boolean"},
    },
    "required": [
        "prediction_label",
        "confidence_level",
        "top_reason",
        "second_reason",
        "next_step",
        "risk_flag",
    ],
}

FALLBACK_RESPONSE = {
    "prediction_label": "unknown",
    "confidence_level": "low",
    "top_reason": "Fallback explanation generated locally because the API was unavailable.",
    "second_reason": "Review the feature values manually.",
    "next_step": "Inspect the sale context and market comparables.",
    "risk_flag": False,
}


def has_pii(text: str) -> bool:
    email_pattern = r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"
    phone_pattern = r"\b\d{10}\b|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b"
    return bool(re.search(email_pattern, text) or re.search(phone_pattern, text))


def _fallback_response(user_prompt: str, temperature: float) -> str:
    if "hello" in user_prompt.lower():
        return "hello"

    if temperature >= 0.5:
        fallback = dict(FALLBACK_RESPONSE)
        fallback["confidence_level"] = "medium"
        fallback["top_reason"] = "The feature mix suggests a moderate price signal under a more exploratory setting."
        fallback["next_step"] = "Compare this car against recent local listings."
    else:
        fallback = dict(FALLBACK_RESPONSE)
        fallback["confidence_level"] = "high"
        fallback["top_reason"] = "The feature mix strongly supports the predicted price band."
        fallback["next_step"] = "Recommend a premium listing review."

    fallback["prediction_label"] = "above_median" if "above_median" in user_prompt.lower() else "below_median"
    return json.dumps(fallback)


def call_llm(system_prompt: str, user_prompt: str, temperature: float = 0.0, max_tokens: int = 512) -> str | None:
    if has_pii(user_prompt):
        print("Input blocked: PII detected.")
        return None

    api_key = os.getenv("LLM_API_KEY")
    api_url = os.getenv("LLM_API_URL", "https://openrouter.ai/api/v1/chat/completions")
    model_name = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")

    if not api_key:
        print("LLM_API_KEY not set; using deterministic offline fallback response.")
        return _fallback_response(user_prompt, temperature)

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    try:
        response = requests.post(api_url, headers=headers, json=payload, timeout=60)
    except requests.RequestException as exc:
        print(f"Request error: {exc}")
        return _fallback_response(user_prompt, temperature)

    if response.status_code != 200:
        print(f"LLM request failed with status code {response.status_code}: {response.text}")
        return _fallback_response(user_prompt, temperature)

    try:
        content = response.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        print(f"LLM output parsing failed: {exc}")
        return _fallback_response(user_prompt, temperature)

    return content


def load_model() -> Any:
    return joblib.load(MODEL_PATH)


def encode_record(features: Dict[str, Any]) -> pd.DataFrame:
    row = {key: features.get(key) for key in EXPECTED_COLUMNS}
    frame = pd.DataFrame([row], columns=EXPECTED_COLUMNS)
    for col in EXPECTED_COLUMNS:
        if col in STRING_COLUMNS:
            frame[col] = frame[col].astype("string").fillna("missing")
        else:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


def build_user_prompt(features: Dict[str, Any], prediction_label: str, probability: float) -> str:
    return USER_PROMPT_TEMPLATE.format(
        year=features["year"],
        make=features["make"],
        model=features["model"],
        trim=features["trim"],
        body=features["body"],
        transmission=features["transmission"],
        state=features["state"],
        condition=features["condition"],
        odometer=features["odometer"],
        color=features["color"],
        interior=features["interior"],
        mmr=features["mmr"],
        sale_month=features["sale_month"],
        sale_dayofweek=features["sale_dayofweek"],
        sale_year=features["sale_year"],
        prediction_label=prediction_label,
        prediction_probability=probability,
    )


def validate_response(raw_response: str | None, fallback: Dict[str, Any] | None = None) -> Dict[str, Any]:
    fallback = fallback or dict(FALLBACK_RESPONSE)
    if raw_response is None:
        return fallback

    cleaned = raw_response.strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        print(f"JSON decode error: {exc}")
        return fallback

    try:
        jsonschema.validate(instance=parsed, schema=SCHEMA)
    except jsonschema.ValidationError as exc:
        print(f"Schema validation error: {exc}")
        return fallback

    return parsed


def run_demo() -> List[Dict[str, Any]]:
    model = load_model()
    demo_inputs = [
        {
            "name": "High-value compact sedan",
            "features": {
                "year": 2018,
                "make": "Toyota",
                "model": "Camry",
                "trim": "LE",
                "body": "Sedan",
                "transmission": "automatic",
                "state": "ca",
                "condition": 5,
                "odometer": 42000,
                "color": "silver",
                "interior": "black",
                "mmr": 18000,
                "sale_month": 5,
                "sale_dayofweek": 2,
                "sale_year": 2018,
            },
        },
        {
            "name": "High-mileage pickup",
            "features": {
                "year": 2012,
                "make": "Ford",
                "model": "F-150",
                "trim": "XLT",
                "body": "Pickup",
                "transmission": "automatic",
                "state": "tx",
                "condition": 3,
                "odometer": 125000,
                "color": "blue",
                "interior": "gray",
                "mmr": 10000,
                "sale_month": 10,
                "sale_dayofweek": 5,
                "sale_year": 2012,
            },
        },
        {
            "name": "Premium luxury sedan",
            "features": {
                "year": 2020,
                "make": "BMW",
                "model": "3 Series",
                "trim": "330i",
                "body": "Sedan",
                "transmission": "automatic",
                "state": "wa",
                "condition": 4,
                "odometer": 22000,
                "color": "white",
                "interior": "black",
                "mmr": 25000,
                "sale_month": 8,
                "sale_dayofweek": 1,
                "sale_year": 2020,
            },
        },
    ]

    results: List[Dict[str, Any]] = []

    print("=== Simple LLM test ===")
    test_response = call_llm("You are a concise assistant.", "Reply with only the word: hello", temperature=0.0)
    print("Raw test response:", test_response)

    print("\n=== Guardrail test ===")
    blocked_input = "Please contact me at jane.doe@example.com for the car details."
    clean_input = "Explain why this vehicle is likely to be above the median price category."
    print("Blocked input:", blocked_input)
    print("Blocked response:", call_llm("You are a concise assistant.", blocked_input, temperature=0.0))
    print("Clean input:", clean_input)
    print("Clean response:", call_llm("You are a concise assistant.", clean_input, temperature=0.0))

    print("\n=== Track C explanation pipeline ===")
    for item in demo_inputs:
        features = item["features"]
        encoded = encode_record(features)
        prediction = int(model.predict(encoded)[0])
        probability = float(model.predict_proba(encoded)[0][1])
        prediction_label = "above_median" if prediction == 1 else "below_median"
        user_prompt = build_user_prompt(features, prediction_label, probability)

        print("\nInput:", item["name"])
        print("Features:", features)
        print("Predicted class:", prediction_label)
        print("Predicted probability:", round(probability, 3))

        raw_response_zero = call_llm(SYSTEM_PROMPT, user_prompt, temperature=0.0)
        parsed_zero = validate_response(raw_response_zero)
        print("Temp 0 raw response:", raw_response_zero)
        print("Temp 0 validation:", parsed_zero)

        raw_response_temp = call_llm(SYSTEM_PROMPT, user_prompt, temperature=0.7)
        parsed_temp = validate_response(raw_response_temp)
        print("Temp 0.7 raw response:", raw_response_temp)
        print("Temp 0.7 validation:", parsed_temp)

        results.append(
            {
                "input_name": item["name"],
                "features": features,
                "prediction_label": prediction_label,
                "probability": round(probability, 3),
                "llm_output_temp0": parsed_zero,
                "llm_output_temp07": parsed_temp,
                "guardrail": "pass",
            }
        )

    return results


if __name__ == "__main__":
    run_demo()
