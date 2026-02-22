import json

import ollama

# The "Worker" model (Your 1B QAT model)
WORKER_MODEL = "gemma3:1b-it-qat"


def worker_task(prompt):
    response = ollama.chat(
        model=WORKER_MODEL,
        messages=[{"role": "system", "content": "Output ONLY raw JSON."}, {"role": "user", "content": prompt}],
    )
    return response["message"]["content"]


def verify_logic(raw_output):
    try:
        data = json.loads(raw_output)
        # Simulation of a 'Verifier' checking specific logic
        for entry in data.get("analysis", []):
            if entry["status"] == "CRITICAL" and entry["temp"] < 80:
                return False, f"Logic Error: {entry['timestamp']} flagged CRITICAL but temp was low."
        return True, "Verified"
    except Exception as e:
        return False, f"Format Error: {str(e)}"


# Experiment
test_prompt = "Analyze these two events: 1. RPM 20, Temp 90. 2. RPM 20, Temp 30. Return as JSON array 'analysis' with 'status' for each."
result = worker_task(test_prompt)
is_valid, msg = verify_logic(result)

print(f"Worker Output: {result}")
print(f"Verifier Status: {msg}")
