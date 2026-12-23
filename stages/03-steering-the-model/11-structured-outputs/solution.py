"""From messy text to validated data: reference solution"""
import json


def extract_json(text):
    """Return the first valid JSON object found in text; raise ValueError if there is none."""
    decoder = json.JSONDecoder()
    for i, char in enumerate(text):
        if char == "{":
            try:
                return decoder.raw_decode(text, i)[0]
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON object in the answer")


def ask(call_model, validate, prompt, attempts=3):
    """Call the model until `validate(data)` accepts the extracted object (it raises ValueError otherwise).

    call_model(messages) receives a list of {"role", "content"}. After a failure append the model's answer
    and a user message containing the error text. Return (data, attempts used).
    When attempts run out return (None, attempts).
    """
    messages = [{"role": "user", "content": prompt}]
    for n in range(1, attempts + 1):
        answer = call_model(messages)
        try:
            data = extract_json(answer)
            validate(data)
            return data, n
        except ValueError as error:
            messages = messages + [
                {"role": "assistant", "content": answer},
                {"role": "user", "content": f"That was not valid: {error}. Answer again with the corrected JSON only."},
            ]
    return None, attempts
