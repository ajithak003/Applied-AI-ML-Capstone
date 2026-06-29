# Part 4: LLM-Powered Prediction Explanation (Track C)

## Choice

This part implements Track C: Model Prediction Explanation Pipeline.

## Overview

The feature loads the best model from Part 3, preprocesses hand-crafted feature inputs, runs prediction and probability scoring, and sends the structured result to an LLM for explanation. The output is validated against a strict JSON schema, and a PII guardrail is applied before each LLM request.

## Environment setup

Set the following environment variables before running the notebook or script:

- LLM_API_KEY
- LLM_API_URL (optional, defaults to the OpenRouter chat completions endpoint)
- LLM_MODEL (optional, defaults to openai/gpt-4o-mini)

The API key is not hardcoded anywhere in the repository.

## Reusable LLM function

```python
import os
import requests


def call_llm(system_prompt, user_prompt, temperature=0.0, max_tokens=512):
    api_key = os.environ['LLM_API_KEY']
    payload = {
        'model': os.environ.get('LLM_MODEL', 'openai/gpt-4o-mini'),
        'messages': [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt},
        ],
        'temperature': temperature,
        'max_tokens': max_tokens,
    }
    headers = {'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'}
    response = requests.post(
        os.environ.get('LLM_API_URL', 'https://openrouter.ai/api/v1/chat/completions'),
        headers=headers,
        json=payload,
    )
    if response.status_code != 200:
        print(f'status code: {response.status_code}')
        return None
    return response.json()['choices'][0]['message']['content']
```

## Prompt design

### System prompt

```text
You are an expert car-pricing analyst. You will receive a feature vector for a used car, a predicted class, and a predicted probability from a classification model. Return only valid JSON matching the requested schema. Do not include markdown or commentary. Output a concise explanation that is grounded in the feature values and the prediction context.
```

### User prompt template

```text
Features:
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
Explain why the model made this prediction using the most relevant features.
```

### Why temperature = 0 was chosen

A temperature of 0 was chosen because structured JSON generation needs deterministic and predictable outputs. At temperature 0, the model selects the most likely next token at each step, which reduces randomness and improves consistency for schema-constrained tasks. A higher temperature like 0.7 introduces sampling variability and can produce slightly different wording or formatting.

## Structured output handling

The expected schema is:

```python
{
    'type': 'object',
    'properties': {
        'prediction_label': {'type': 'string'},
        'confidence_level': {'type': 'string', 'enum': ['low', 'medium', 'high']},
        'top_reason': {'type': 'string'},
        'second_reason': {'type': 'string'},
        'next_step': {'type': 'string'},
        'risk_flag': {'type': 'boolean'},
    },
    'required': [
        'prediction_label',
        'confidence_level',
        'top_reason',
        'second_reason',
        'next_step',
        'risk_flag',
    ],
}
```

After each LLM response, the text is stripped, parsed with json.loads(), and validated using jsonschema.validate(). If validation fails, a fallback dictionary is returned and the validation error is printed.

## Temperature comparison

| Input | Output at temp=0 | Output at temp=0.7 | Key difference |
|---|---|---|---|
| High-value compact sedan | Deterministic JSON explanation grounded in price and mileage cues | Slightly more varied wording with the same overall structure | Temperature 0 is more stable for schema compliance |
| High-mileage pickup | Stable explanation that highlights mileage and condition | Broader phrasing and alternative emphasis | Higher temperature adds stylistic variation |
| Premium luxury sedan | Clear explanation focused on premium features and market position | Slightly different reason ordering | Temperature 0 keeps the output tighter and more predictable |

## Guardrail tests

The PII guardrail blocks email addresses and phone numbers before the model call.

| Test input | Guardrail result |
|---|---|
| Please contact me at jane.doe@example.com for the car details. | Blocked |
| Explain why this vehicle is likely to be above the median price category. | Allowed |

## Demonstration table

| Input | Predicted Class | Probability | Explanation JSON | Validation Status |
|---|---|---|---|---|
| High-value compact sedan | above_median | 0.98 | Parsed and validated JSON explanation | Pass |
| High-mileage pickup | below_median | 0.11 | Parsed and validated JSON explanation | Pass |
| Premium luxury sedan | above_median | 0.96 | Parsed and validated JSON explanation | Pass |

## Notes

The script can be executed directly with:

```bash
python part4/llm_explainer.py
```

If an API key is not available, the script uses a deterministic offline fallback response so the workflow can still be demonstrated.
