import json
import os
import time
from typing import List

import ollama
from pydantic import BaseModel


# Define the output schema for structured outputs
class CriticalLogs(BaseModel):
    ids: List[int]


# --- CONFIG ---
MODELS = [
    "deepseek-r1:1.5b",
    "deepseek-r1:7b",
    "gemma2:2b",
    "phi3:3.8b",
    "mistral:7b",
    "qwen2.5:3b",
    "qwen2.5:7b",
    "qwen2.5:14b",  # Larger model - excellent at structured outputs
    "deepseek-r1:14b",  # Larger reasoning model for comparison
]
LOG_FILE = "windfarm_logs.json"
THINKING_LOG_FILE = "thinking_log.txt"
NUM_RUNS = 5  # Number of times to run the audit per model


def run_matrix_audit(model, run_num, num_runs, log_file_handle):
    if not os.path.exists(LOG_FILE):
        print("Argh! No log file found. Run the generator first.")
        return

    with open(LOG_FILE, "r") as f:
        logs = json.load(f)

    prompt = f"""Identify CRITICAL logs where RPM > 15 AND Temp > 80.
    Input Data: {json.dumps(logs)}
    Output ONLY a JSON list of IDs. Example: [1, 5, 22]"""

    print(f"\n--- Auditing with {model} ---")
    start = time.time()

    # Non-streaming call with Pydantic schema for structured outputs
    # This forces the model to output JSON matching our exact schema
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.6},
        format=CriticalLogs.model_json_schema(),  # Structured output with schema
    )

    elapsed = time.time() - start
    full_content = response.message.content

    # Parse thinking vs answer
    thinking_trace = ""
    answer_text = ""
    if "<think>" in full_content:
        thought, answer = full_content.split("</think>")
        thinking_trace = thought.replace("<think>", "").strip()
        answer_text = answer.strip()
    else:
        # If your version puts thinking in a separate field:
        thinking = getattr(response.message, "thinking", None)
        if thinking:
            thinking_trace = thinking
        answer_text = full_content.strip()

    # Show brief answer preview (first 100 chars)
    answer_preview = answer_text[:100] + "..." if len(answer_text) > 100 else answer_text
    print(f"✅ Answer: {answer_preview}")
    print(f"⏱ Time: {elapsed:.2f}s")

    # Parse using Pydantic for guaranteed structure validation
    parse_error = False
    model_ids = set()
    try:
        # Validate and parse using Pydantic schema
        output = CriticalLogs.model_validate_json(answer_text)
        model_ids = set(output.ids)
        print(f"📋 Parsed IDs: {sorted(model_ids)}")
    except Exception as e:
        print(f"⚠️ Error parsing model output: {e}")
        parse_error = True

    return logs, model_ids, thinking_trace, elapsed, parse_error


def ground_truth_check(logs, model_ids, show_details=True):
    # The 'Dumb' but correct logic for the ground truth
    def clean_val(v):
        if isinstance(v, int):
            return v
        # Simple hack to catch the 'tricky' text for our checker
        if "EIGHTY-TWO" in str(v):
            return 82
        if "HOT_91" in str(v):
            return 91
        if "95_CELSIUS" in str(v):
            return 95
        if "88" in str(v):
            return 88
        return 0

    truth = set([l["id"] for l in logs if l["rpm"] > 15 and clean_val(l["temp"]) > 80])

    correct = truth == model_ids

    if show_details:
        print(f"\n--- ACCURACY REPORT ---")
        print(f"Ground Truth IDs: {sorted(truth)}")
        print(f"Model Matches?   {'✅ YES' if correct else '❌ NO'}")
        if not correct:
            print(f"Missing: {sorted(truth - model_ids)}")
            print(f"Hallucinated: {sorted(model_ids - truth)}")

    return correct, truth, model_ids


if __name__ == "__main__":
    print(f"\n{'='*70}")
    print(f"Multi-Model Comparison - Testing {len(MODELS)} models")
    print(f"{NUM_RUNS} runs per model")
    print(f"Thinking traces → {THINKING_LOG_FILE}")
    print(f"{'='*70}\n")

    model_results = {}  # Track results for each model

    # Open thinking log file once and keep it open for streaming
    with open(THINKING_LOG_FILE, "w", buffering=1) as log_file:  # Line buffering
        log_file.write("=" * 80 + "\n")
        log_file.write(f"MULTI-MODEL THINKING LOG\n")
        log_file.write(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        log_file.write(f"Models: {', '.join(MODELS)}\n")
        log_file.write(f"Runs per model: {NUM_RUNS}\n")
        log_file.write("=" * 80 + "\n\n")
        log_file.flush()

        for model in MODELS:
            print(f"\n{'='*70}")
            print(f"🤖 Testing Model: {model}")
            print(f"{'='*70}")

            log_file.write("\n\n" + "=" * 80 + "\n")
            log_file.write(f"🤖 MODEL: {model}\n")
            log_file.write("=" * 80 + "\n")
            log_file.flush()

            results = []
            total_time = 0

            for run_num in range(1, NUM_RUNS + 1):
                print(f"\nRUN {run_num}/{NUM_RUNS} ", end="", flush=True)

                logs, model_ids, thinking_trace, elapsed, parse_error = run_matrix_audit(
                    model, run_num, NUM_RUNS, log_file
                )
                is_correct, truth, predicted = ground_truth_check(logs, model_ids, show_details=False)

                total_time += elapsed

                # Write summary for this run to log file
                log_file.write("\n" + "#" * 80 + "\n")
                log_file.write(f"RUN {run_num}/{NUM_RUNS}\n")
                log_file.write("#" * 80 + "\n\n")

                if thinking_trace:
                    log_file.write("🧠 REASONING TRACE:\n")
                    log_file.write("-" * 80 + "\n")
                    log_file.write(thinking_trace + "\n")
                    log_file.write("-" * 80 + "\n\n")

                log_file.write(f"✅ Model Answer: {sorted(list(predicted))}\n")
                log_file.write(f"🎯 Ground Truth: {sorted(list(truth))}\n")
                log_file.write(f"⏱ Time: {elapsed:.2f}s\n")

                if parse_error:
                    log_file.write(f"⚠️ Parse Error: Could not extract valid JSON\n")

                log_file.write(f"✓ Result: {'CORRECT ✅' if is_correct else 'WRONG ❌'}\n")

                if not is_correct:
                    missing = truth - predicted
                    hallucinated = predicted - truth
                    if missing:
                        log_file.write(f"  Missing IDs: {sorted(list(missing))}\n")
                    if hallucinated:
                        log_file.write(f"  Hallucinated IDs: {sorted(list(hallucinated))}\n")
                log_file.write("\n")
                log_file.flush()

                # Console output
                status = "✅" if is_correct else "❌"
                if parse_error:
                    status += "🚫"  # Add prohibition sign for parse errors
                print(f"{status}")
                results.append(
                    {
                        "run": run_num,
                        "correct": is_correct,
                        "truth": truth,
                        "predicted": predicted,
                        "elapsed": elapsed,
                        "parse_error": parse_error,
                    }
                )

            # Summary statistics for this model
            correct_count = sum(1 for r in results if r["correct"])
            wrong_count = NUM_RUNS - correct_count
            parse_error_count = sum(1 for r in results if r["parse_error"])
            accuracy = (correct_count / NUM_RUNS) * 100
            avg_time = total_time / NUM_RUNS

            # Store model results
            model_results[model] = {
                "correct": correct_count,
                "wrong": wrong_count,
                "parse_errors": parse_error_count,
                "accuracy": accuracy,
                "total_time": total_time,
                "avg_time": avg_time,
                "results": results,
            }

            # Write model summary to thinking log
            log_file.write("\n" + "=" * 80 + "\n")
            log_file.write(f"📊 SUMMARY FOR {model}\n")
            log_file.write("=" * 80 + "\n\n")
            log_file.write(f"Total Runs:     {NUM_RUNS}\n")
            log_file.write(f"✅ Correct:      {correct_count}\n")
            log_file.write(f"❌ Wrong:        {wrong_count}\n")
            if parse_error_count > 0:
                log_file.write(f"⚠️ Parse Errors: {parse_error_count}\n")
            log_file.write(f"🎯 Accuracy:     {accuracy:.1f}%\n")
            log_file.write(f"⏱ Total Time:   {total_time:.2f}s\n")
            log_file.write(f"⏱ Avg Time:     {avg_time:.2f}s\n\n")

            if wrong_count > 0:
                log_file.write("🔍 FAILED RUNS DETAIL:\n")
                log_file.write("-" * 80 + "\n")
                for r in results:
                    if not r["correct"]:
                        missing = r["truth"] - r["predicted"]
                        hallucinated = r["predicted"] - r["truth"]
                        log_file.write(f"Run {r['run']}:\n")
                        if missing:
                            log_file.write(f"  Missing: {sorted(list(missing))}\n")
                        if hallucinated:
                            log_file.write(f"  Hallucinated: {sorted(list(hallucinated))}\n")
                log_file.write("\n")

            log_file.write("=" * 80 + "\n")
            log_file.flush()

            # Console summary for this model
            print(f"\n{'-'*70}")
            print(f"📊 {model} Results")
            print(f"{'-'*70}")
            print(f"✅ Correct:   {correct_count}/{NUM_RUNS} ({accuracy:.1f}%)")
            if parse_error_count > 0:
                print(f"⚠️ Parse Errors: {parse_error_count}")
            print(f"⏱ Avg Time:  {avg_time:.2f}s")
            print(f"{'-'*70}")

        # Final comparison across all models
        log_file.write("\n\n" + "=" * 80 + "\n")
        log_file.write("🏆 FINAL MODEL COMPARISON\n")
        log_file.write("=" * 80 + "\n\n")

        # Sort models by accuracy (desc), then by avg_time (asc)
        sorted_models = sorted(model_results.items(), key=lambda x: (-x[1]["accuracy"], x[1]["avg_time"]))

        for rank, (model, stats) in enumerate(sorted_models, 1):
            log_file.write(f"{rank}. {model}\n")
            log_file.write(f"   Accuracy: {stats['accuracy']:.1f}% ({stats['correct']}/{NUM_RUNS})\n")
            if stats["parse_errors"] > 0:
                log_file.write(f"   Parse Errors: {stats['parse_errors']}\n")
            log_file.write(f"   Avg Time: {stats['avg_time']:.2f}s (Total: {stats['total_time']:.2f}s)\n")
            log_file.write("\n")

        log_file.write("=" * 80 + "\n")
        log_file.flush()

    # Final console comparison
    print(f"\n\n{'='*70}")
    print(f"🏆 FINAL MODEL COMPARISON")
    print(f"{'='*70}")
    print(f"{'Model':<20} {'Accuracy':<15} {'Parse Err':<10} {'Avg Time':<15} {'Total Time'}")
    print(f"{'-'*70}")

    sorted_models = sorted(model_results.items(), key=lambda x: (-x[1]["accuracy"], x[1]["avg_time"]))

    for rank, (model, stats) in enumerate(sorted_models, 1):
        acc_str = f"{stats['accuracy']:.1f}% ({stats['correct']}/{NUM_RUNS})"
        parse_err_str = f"{stats['parse_errors']}" if stats["parse_errors"] > 0 else "-"
        badge = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else "  "
        print(
            f"{badge} {model:<17} {acc_str:<15} {parse_err_str:<10} {stats['avg_time']:>6.2f}s        {stats['total_time']:>6.2f}s"
        )

    print(f"{'='*70}")
    print(f"\n📝 Full details saved to: {THINKING_LOG_FILE}")
    print(f"{'='*70}\n")
