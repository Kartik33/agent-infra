"""
Local LLM Benchmark Suite
==========================
Benchmarks local language models on Apple Silicon using streaming
to capture detailed timing: prompt processing, reasoning, and response phases.

Uses /v1/chat/completions (streaming) on both backends for fair comparison.

Hardware: Mac Studio M3 Ultra (512GB RAM, 192-core GPU)
Backends: Ollama, LM Studio

Usage:
    python run_model_benchmark.py                          # Run all installed models
    python run_model_benchmark.py --model llama3.3:70b     # Run specific model
    python run_model_benchmark.py --backend ollama         # Ollama only
    python run_model_benchmark.py --backend lmstudio       # LM Studio only
    python run_model_benchmark.py --list                   # List models and status
    python run_model_benchmark.py --fresh                  # Clear previous results first

Results saved to: benchmarks/results/model_benchmark.csv
Raw responses saved to: benchmarks/responses/
"""

import json
import time
import csv
import os
import sys
import urllib.request
from datetime import datetime

# --- Configuration ---

HARDWARE = "Mac Studio M3 Ultra — 512GB RAM, 192-core GPU, 4TB SSD"
BASE_DIR = "/Users/kartik/workspace/agent-infra/benchmarks"
RESULTS_CSV = os.path.join(BASE_DIR, "results", "model_benchmark.csv")
RESPONSES_DIR = os.path.join(BASE_DIR, "responses")

BACKENDS = {
    "ollama": "http://localhost:11434",
    "lmstudio": "http://127.0.0.1:1234",
}

# Reasoning field name differs between backends (same endpoint)
REASONING_FIELD = {
    "ollama": "reasoning",
    "lmstudio": "reasoning_content",
}

# Sampling parameters — deterministic for reproducibility
SAMPLING = {
    "temperature": 0,
    "top_k": 1,
    "top_p": 0,
    "repeat_penalty": 1.0,
}

NUM_RUNS = 3

CSV_HEADERS = [
    "timestamp", "backend", "model", "model_size", "quantization",
    "category", "model_type", "task_type", "run",
    "ttft_s",
    "reasoning_tokens", "reasoning_time_s", "reasoning_tok_s",
    "response_tokens", "response_time_s", "response_tok_s",
    "total_tokens", "total_time_s", "total_tok_s",
]

# --- Models ---

MODELS = {
    "ollama": {
        "deepseek-r1:70b-llama-distill-q8_0": {
            "size": "70B", "quant": "Q8", "ram_gb": 74,
            "category": "large", "type": "reasoning",
        },
    },
    "lmstudio": {
        "deepseek-r1-distill-llama-70b@8bit": {
            "size": "70B", "quant": "Q8", "ram_gb": 74,
            "category": "large", "type": "reasoning",
        },
    },
}

# --- Test Prompts ---

PROMPTS = {
    "architecture": (
        "I am building an MSME agent platform for small businesses in India. "
        "The platform needs to handle document processing (invoices, GST returns), "
        "provide business insights, and connect MSMEs with relevant government schemes. "
        "Design the system architecture - what services, databases, APIs, and "
        "infrastructure would you recommend? Consider scalability, cost-effectiveness "
        "for a startup, and the Indian market context. Think step by step."
    ),
    "summarize": (
        "Summarize the key differences between microservices and monolithic architecture. "
        "When should a startup choose one over the other? Keep it concise - 5 bullet points max."
    ),
    "debug": (
        "I have a Python FastAPI app that returns 422 errors when receiving POST requests "
        "with nested JSON objects. The Pydantic model uses Optional fields with default None. "
        "The request works in Postman but fails from the React frontend. What are the most "
        "likely causes and how would you debug this step by step?"
    ),
}


# --- Helpers ---

def ensure_dirs():
    os.makedirs(os.path.join(BASE_DIR, "results"), exist_ok=True)
    os.makedirs(RESPONSES_DIR, exist_ok=True)
    if not os.path.exists(RESULTS_CSV):
        _write_csv_headers()


def _write_csv_headers():
    with open(RESULTS_CSV, "w", newline="") as f:
        csv.writer(f).writerow(CSV_HEADERS)


def clear_results():
    if os.path.exists(RESULTS_CSV):
        os.remove(RESULTS_CSV)
    _write_csv_headers()
    for fname in os.listdir(RESPONSES_DIR):
        if fname.endswith(".txt"):
            os.remove(os.path.join(RESPONSES_DIR, fname))
    print("Cleared previous results.\n")


def is_backend_available(backend):
    try:
        urllib.request.urlopen(f"{BACKENDS[backend]}/v1/models", timeout=5)
        return True
    except Exception:
        return False


def is_ollama_model_installed(model_name):
    try:
        req = urllib.request.Request(
            f"{BACKENDS['ollama']}/api/show",
            data=json.dumps({"name": model_name}).encode(),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=5)
        return True
    except Exception:
        return False


def append_csv_row(row):
    with open(RESULTS_CSV, "a", newline="") as f:
        csv.writer(f).writerow(row)


def save_response(backend, model_name, model_info, task_type, reasoning_text, response_text, metrics):
    safe_name = model_name.replace(":", "_").replace("/", "_").replace("@", "_")
    resp_file = os.path.join(RESPONSES_DIR, f"{backend}_{safe_name}_{task_type}.txt")
    with open(resp_file, "w") as f:
        f.write(f"Backend: {backend}\n")
        f.write(f"Model: {model_name}\n")
        f.write(f"Size: {model_info['size']} ({model_info['quant']})\n")
        f.write(f"Task: {task_type}\n")
        f.write(f"Hardware: {HARDWARE}\n")
        f.write(f"Sampling: {SAMPLING}\n")
        f.write(f"Timestamp: {datetime.now().isoformat()}\n")
        f.write(f"\n--- Metrics ---\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")
        if reasoning_text:
            f.write(f"\n{'=' * 80}\n")
            f.write(f"REASONING:\n{'=' * 80}\n\n")
            f.write(reasoning_text)
        f.write(f"\n\n{'=' * 80}\n")
        f.write(f"RESPONSE:\n{'=' * 80}\n\n")
        f.write(response_text)


# --- Ollama model management ---

def load_ollama_model(model_name):
    print(f"  Loading model...", end="", flush=True)
    try:
        data = json.dumps({"model": model_name, "prompt": "", "keep_alive": "30m"}).encode()
        req = urllib.request.Request(
            f"{BACKENDS['ollama']}/api/generate", data=data,
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=300)
        print(" ready")
        return True
    except Exception as e:
        print(f" FAILED: {e}")
        return False


def unload_ollama_model(model_name):
    print(f"  Unloading...", end="", flush=True)
    try:
        data = json.dumps({"model": model_name, "prompt": "", "keep_alive": 0}).encode()
        req = urllib.request.Request(
            f"{BACKENDS['ollama']}/api/generate", data=data,
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=60)
        print(" done")
    except Exception:
        print(" (may need manual unload)")


# --- Streaming benchmark ---

def run_task(backend, base_url, model_name, model_info, task_type, prompt, run_num):
    """Run a benchmark task via streaming /v1/chat/completions.

    Measures three phases by reading the stream:
      1. TTFT (time to first token) — prompt processing
      2. Reasoning phase — tokens in the reasoning/reasoning_content field
      3. Response phase — tokens in the content field
    """
    print(f"  [{task_type} run {run_num}/{NUM_RUNS}] ", end="", flush=True)

    reasoning_field = REASONING_FIELD[backend]

    data = json.dumps({
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "temperature": SAMPLING["temperature"],
        "top_k": SAMPLING["top_k"],
        "top_p": SAMPLING["top_p"],
        "repeat_penalty": SAMPLING["repeat_penalty"],
    }).encode()

    try:
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions", data=data,
            headers={"Content-Type": "application/json"},
        )

        request_start = time.time()
        resp = urllib.request.urlopen(req, timeout=900)

        # Phase tracking
        ttft = None               # time to first token
        reasoning_tokens = 0
        reasoning_start = None
        reasoning_end = None
        response_tokens = 0
        response_start = None
        response_end = None
        reasoning_text = ""
        response_text = ""

        # Read SSE stream
        buffer = ""
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line or not line.startswith("data: "):
                continue
            payload = line[6:]  # strip "data: "
            if payload == "[DONE]":
                break

            chunk = json.loads(payload)
            delta = chunk.get("choices", [{}])[0].get("delta", {})
            now = time.time()

            # Check for reasoning token
            r_text = delta.get(reasoning_field, "")
            c_text = delta.get("content", "")

            if r_text:
                if ttft is None:
                    ttft = now - request_start
                if reasoning_start is None:
                    reasoning_start = now
                reasoning_tokens += 1
                reasoning_end = now
                reasoning_text += r_text

            if c_text:
                if ttft is None:
                    ttft = now - request_start
                if response_start is None:
                    response_start = now
                response_tokens += 1
                response_end = now
                response_text += c_text

        resp.close()
        total_end = time.time()

        # Calculate metrics
        if ttft is None:
            ttft = 0

        reasoning_time = (reasoning_end - reasoning_start) if (reasoning_start and reasoning_end and reasoning_end > reasoning_start) else 0
        reasoning_tps = reasoning_tokens / reasoning_time if reasoning_time > 0 else 0

        response_time = (response_end - response_start) if (response_start and response_end and response_end > response_start) else 0
        response_tps = response_tokens / response_time if response_time > 0 else 0

        total_tokens = reasoning_tokens + response_tokens
        total_gen_time = (total_end - request_start) - ttft  # generation time excluding prompt processing
        total_tps = total_tokens / total_gen_time if total_gen_time > 0 else 0

        print(f"ttft:{ttft:.1f}s  "
              f"think:{reasoning_tokens}tok/{reasoning_time:.1f}s={reasoning_tps:.1f}tok/s  "
              f"resp:{response_tokens}tok/{response_time:.1f}s={response_tps:.1f}tok/s  "
              f"total:{total_tps:.1f}tok/s")

        # Save CSV
        append_csv_row([
            datetime.now().isoformat(), backend, model_name,
            model_info["size"], model_info["quant"],
            model_info["category"], model_info["type"], task_type, run_num,
            f"{ttft:.2f}",
            reasoning_tokens, f"{reasoning_time:.1f}", f"{reasoning_tps:.1f}",
            response_tokens, f"{response_time:.1f}", f"{response_tps:.1f}",
            total_tokens, f"{total_gen_time:.1f}", f"{total_tps:.1f}",
        ])

        # Save response (first run only — deterministic)
        if run_num == 1:
            metrics = {
                "ttft_s": f"{ttft:.2f}",
                "reasoning_tokens": reasoning_tokens,
                "reasoning_time_s": f"{reasoning_time:.1f}",
                "reasoning_tok/s": f"{reasoning_tps:.1f}",
                "response_tokens": response_tokens,
                "response_time_s": f"{response_time:.1f}",
                "response_tok/s": f"{response_tps:.1f}",
                "total_tokens": total_tokens,
                "total_gen_time_s": f"{total_gen_time:.1f}",
                "total_tok/s": f"{total_tps:.1f}",
            }
            save_response(backend, model_name, model_info, task_type,
                          reasoning_text, response_text, metrics)

        return {
            "ttft": ttft,
            "reasoning_tps": reasoning_tps, "reasoning_time": reasoning_time,
            "response_tps": response_tps, "response_time": response_time,
            "total_tps": total_tps, "total_tokens": total_tokens,
        }

    except Exception as e:
        print(f"FAILED: {e}")
        return None


def benchmark_model(backend, model_name, model_info):
    """Benchmark a model across all task types with multiple runs."""
    base_url = BACKENDS[backend]

    print(f"\n{'=' * 60}")
    print(f"  {backend}: {model_name}")
    print(f"  {model_info['size']} | {model_info['quant']} | ~{model_info['ram_gb']}GB RAM | {model_info['type']}")
    print(f"  Runs per task: {NUM_RUNS}")
    print(f"{'=' * 60}")

    if backend == "ollama":
        if not load_ollama_model(model_name):
            return 0

    completed = 0
    for task_type, prompt in PROMPTS.items():
        results = []
        for run_num in range(1, NUM_RUNS + 1):
            r = run_task(backend, base_url, model_name, model_info, task_type, prompt, run_num)
            if r:
                results.append(r)
        if results:
            avg_think_tps = sum(r["reasoning_tps"] for r in results) / len(results)
            avg_resp_tps = sum(r["response_tps"] for r in results) / len(results)
            avg_total_tps = sum(r["total_tps"] for r in results) / len(results)
            avg_ttft = sum(r["ttft"] for r in results) / len(results)
            print(f"  [{task_type} AVG] ttft:{avg_ttft:.1f}s  "
                  f"think:{avg_think_tps:.1f}tok/s  resp:{avg_resp_tps:.1f}tok/s  "
                  f"total:{avg_total_tps:.1f}tok/s  ({len(results)} runs)")
            completed += 1

    if backend == "ollama":
        unload_ollama_model(model_name)

    return completed


# --- List ---

def list_models():
    print(f"Hardware: {HARDWARE}")
    print(f"Sampling: {SAMPLING}")
    print(f"Runs per task: {NUM_RUNS}\n")

    for backend, models in MODELS.items():
        available = is_backend_available(backend)
        print(f"{backend} ({'UP' if available else 'DOWN'}):")
        print(f"  {'Status':<12} {'Size':>6} {'Quant':>5} {'RAM':>5} {'Type':>10}  Model")
        print(f"  {'-' * 70}")
        for name, info in models.items():
            if backend == "ollama":
                status = "INSTALLED" if is_ollama_model_installed(name) else "NOT FOUND"
            else:
                status = "AVAILABLE" if available else "API DOWN"
            print(f"  {status:<12} {info['size']:>6} {info['quant']:>5} "
                  f"{info['ram_gb']:>3}GB {info['type']:>10}  {name}")
        print()


# --- Main ---

def print_header():
    print(f"\n{'#' * 60}")
    print(f"  Local LLM Benchmark Suite")
    print(f"  {HARDWARE}")
    print(f"  Sampling: temp={SAMPLING['temperature']} top_k={SAMPLING['top_k']} "
          f"top_p={SAMPLING['top_p']} repeat_penalty={SAMPLING['repeat_penalty']}")
    print(f"  Runs per task: {NUM_RUNS}")
    print(f"  Tasks: {', '.join(PROMPTS.keys())}")
    print(f"  Endpoint: /v1/chat/completions (streaming)")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#' * 60}\n")


def main():
    ensure_dirs()

    if "--list" in sys.argv:
        list_models()
        return

    if "--fresh" in sys.argv:
        clear_results()

    print_header()

    target_backend = "both"
    if "--backend" in sys.argv:
        idx = sys.argv.index("--backend")
        target_backend = sys.argv[idx + 1]

    target_model = None
    if "--model" in sys.argv:
        idx = sys.argv.index("--model")
        target_model = sys.argv[idx + 1]

    total_start = time.time()
    total_models = 0
    total_tasks = 0

    for backend, models in MODELS.items():
        if target_backend != "both" and backend != target_backend:
            continue
        if not is_backend_available(backend):
            print(f"{backend}: API not reachable, skipping")
            continue

        if target_model:
            to_run = {target_model: models[target_model]} if target_model in models else {}
        else:
            if backend == "ollama":
                to_run = {k: v for k, v in models.items() if is_ollama_model_installed(k)}
            else:
                to_run = models

        if to_run:
            print(f"{backend}: {len(to_run)} model(s) x {len(PROMPTS)} tasks x {NUM_RUNS} runs")
            for model_name, model_info in to_run.items():
                completed = benchmark_model(backend, model_name, model_info)
                total_tasks += completed
                total_models += 1

    elapsed = time.time() - total_start
    print(f"\n{'#' * 60}")
    print(f"  DONE — {total_models} models, {total_tasks} tasks in {elapsed:.0f}s")
    print(f"  Results: {RESULTS_CSV}")
    print(f"  Responses: {RESPONSES_DIR}/")
    print(f"{'#' * 60}\n")


if __name__ == "__main__":
    main()
