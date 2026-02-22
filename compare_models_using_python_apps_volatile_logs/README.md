# Local LLM Model Comparison - Log Analysis Task

## Project Overview

This project benchmarks multiple local LLM models against a real-world log parsing task. It tests how well different models can identify critical wind turbine alerts from messy JSON log data with inconsistent formatting.

**Core Learning Goals:**
- Working with local models via Ollama Python SDK
- Implementing structured outputs using Pydantic schemas
- Comparing model accuracy, speed, and reliability
- Handling real-world data inconsistencies (mixed data types)
- Systematic model benchmarking and evaluation

## The Challenge

**Task:** Identify all critical wind turbine logs where BOTH conditions are met:
- RPM > 15
- Temperature > 80

**The Twist:** The input data (`windfarm_logs.json`) contains deliberately messy formatting:
- Some temperatures are integers: `"temp": 83`
- Others are encoded strings: `"TEMP_HIGH_88"`, `"95_CELSIUS"`, `"EIGHTY-TWO"`, `"HOT_91"`

This tests whether models can handle data quality issues that exist in real production systems.

### Example Input Data

```json
[
  {
    "id": 0,
    "rpm": 18,
    "temp": "TEMP_HIGH_88"  // ✅ CRITICAL: rpm>15 AND temp>80
  },
  {
    "id": 1,
    "rpm": 12,
    "temp": 44              // ❌ Not critical: rpm≤15
  },
  {
    "id": 7,
    "rpm": 22,
    "temp": "95_CELSIUS"     // ✅ CRITICAL: rpm>15 AND temp>80
  },
  {
    "id": 18,
    "rpm": 11,
    "temp": "HOT_91"         // ❌ Not critical: rpm≤15 (even though temp>80)
  },
  {
    "id": 26,
    "rpm": 17,
    "temp": "EIGHTY-TWO"     // ✅ CRITICAL: rpm>15 AND temp>80
  }
]
```

Models must correctly parse the string-encoded temperatures AND apply the logical conditions.

## Files

### `compare_models_scanning_logs.py`
Main benchmark script that:
- Tests 9 different models (ranging from 1.5B to 14B parameters)
- Runs each model 5 times for statistical reliability
- Uses Pydantic schema to enforce structured JSON output
- Tracks accuracy, parse errors, and execution time
- Generates detailed thinking logs for reasoning analysis
- Produces ranked comparison of all models

**Models Tested:**
- deepseek-r1 family (1.5b, 7b, 14b) - reasoning models
- gemma2:2b
- phi3:3.8b
- mistral:7b
- qwen2.5 family (3b, 7b, 14b)

### `generate_logs.py`
Simple proof-of-concept demonstrating a worker-verifier pattern with local models. Shows an alternative architecture where:
- A small worker model generates output
- A verifier checks the logic/format

Not directly used in the main benchmark, but explores a different prompting architecture.

### `windfarm_logs.json`
Test dataset containing 152 wind turbine log entries with mixed data formats. Auto-generated to include edge cases.

### `thinking_log.txt` / `thinking_log_01.txt`
Output files containing:
- Detailed reasoning traces from models (when available)
- Per-run results for each model
- Summary statistics (accuracy, timing)
- Final ranked comparison

## Key Technical Concepts

### 1. Structured Outputs with Pydantic
```python
class CriticalLogs(BaseModel):
    ids: List[int]

response = ollama.chat(
    model=model,
    messages=[...],
    format=CriticalLogs.model_json_schema()  # Forces schema compliance
)
```

Ensures models return parseable JSON in the exact format needed, reducing downstream errors.

### 2. Reasoning Model Support
DeepSeek-R1 models include explicit thinking traces:
```python
if "<think>" in full_content:
    thought, answer = full_content.split("</think>")
    # Process thinking separately from answer
```

### 3. Ground Truth Validation
The script implements a "clean_val" function that correctly parses the messy temperature strings, establishing the ground truth to compare model outputs against.

### 4. Multiple Runs for Statistical Confidence
Each model is tested 5 times because:
- Models have non-zero temperature (0.6) for variation
- Catches consistency issues
- Provides confidence intervals for accuracy

## How to Run

### Prerequisites
```bash
# Install Ollama from https://ollama.ai
# Pull the models you want to test:
ollama pull deepseek-r1:1.5b
ollama pull qwen2.5:3b
# ... etc

# Install Python dependencies
pip install -r requirements.txt
```

### Execution
```bash
python compare_models_scanning_logs.py
```

Expected runtime: 5-30 minutes depending on models and hardware.

## Output & Results

### Example Run Output

```
RUN 5/5
--- Auditing with qwen2.5:14b ---
✅ Answer: {
  "ids": [0, 4, 7, 12, 18, 20, 29]
}
⏱ Time: 1.96s
📋 Parsed IDs: [0, 4, 7, 12, 18, 20, 29]
❌

----------------------------------------------------------------------
📊 qwen2.5:14b Results
----------------------------------------------------------------------
✅ Correct:   0/5 (0.0%)
⏱ Avg Time:  7.38s
----------------------------------------------------------------------

======================================================================
🤖 Testing Model: deepseek-r1:14b
======================================================================

RUN 1/5
--- Auditing with deepseek-r1:14b ---
✅ Answer: { "ids": [0,7,12,14,20,26,29] }
⏱ Time: 108.65s
📋 Parsed IDs: [0, 7, 12, 14, 20, 26, 29]
✅
```

### Final Benchmark Results

```
======================================================================
🏆 FINAL MODEL COMPARISON
======================================================================
Model                Accuracy        Parse Err  Avg Time        Total Time
----------------------------------------------------------------------
🥇 deepseek-r1:14b   100.0% (5/5)    -           75.88s        379.40s
🥈 qwen2.5:3b        0.0% (0/5)      -            1.92s          9.59s
🥉 phi3:3.8b         0.0% (0/5)      -            2.30s         11.50s
   gemma2:2b         0.0% (0/5)      -            4.38s         21.92s
   mistral:7b        0.0% (0/5)      -            4.42s         22.10s
   qwen2.5:7b        0.0% (0/5)      -            4.72s         23.58s
   qwen2.5:14b       0.0% (0/5)      -            7.38s         36.91s
   deepseek-r1:1.5b  0.0% (0/5)      -           45.28s        226.42s
   deepseek-r1:7b    0.0% (0/5)      -           64.99s        324.96s
======================================================================
```

**Key Observations:**
- Only deepseek-r1:14b achieved 100% accuracy (5/5 correct)
- All other models failed to correctly parse the string-encoded temperatures
- Fastest models (qwen2.5:3b, phi3:3.8b) ~2-4s avg, but 0% accuracy
- The reasoning overhead in deepseek-r1:14b (~76s/run) provides the accuracy needed
- Model size alone doesn't guarantee success (qwen2.5:14b failed despite being large)

**Console Output:**
- Live progress for each model and run (✅/❌ indicators)
- Per-model summary (accuracy %, avg time)
- Final ranked leaderboard with medals 🥇🥈🥉

**Thinking Log File:**
- Full reasoning traces from each run
- Detailed error analysis (missing IDs, hallucinated IDs)
- Comprehensive statistics for later analysis

## Key Learnings

1. **Structured outputs are critical** - Raw JSON parsing from LLM text is unreliable; Pydantic schemas enforce compliance

2. **Model size ≠ accuracy** - The 14B qwen2.5 model failed while deepseek-r1:14b succeeded; architecture and training matter more than parameters

3. **Reasoning models excel at edge cases** - DeepSeek-R1's explicit reasoning process correctly handled the string-encoded temperatures that stumped all other models

4. **Speed vs Accuracy tradeoff** - Fast models (2-7s) provided 0% accuracy; the 76s reasoning model got 100%. Choose based on your use case.

5. **Data quality matters** - Real-world logs have inconsistent formatting; this benchmark shows most models struggle with non-numeric data parsing

6. **Reasoning traces help debugging** - When models fail, seeing their "thinking" reveals why (logged to thinking_log.txt)

7. **Benchmarking reveals surprises** - Assumptions about "best" models often don't hold; empirical testing is essential

## Potential Extensions

- Add more models as they're released
- Test different temperature settings
- Vary the complexity of the log parsing rules
- Implement few-shot prompting vs zero-shot
- Add cost analysis (inference time × power consumption)
- Test multimodal models if logs include images/charts

## Dependencies

- **ollama**: Python SDK for Ollama local model runtime
- **pydantic**: Schema validation and structured outputs
- **pandas**: Listed but not used in current version (future data analysis?)

---

*This is a learning project exploring practical local LLM usage patterns, structured outputs, and systematic model evaluation.*
