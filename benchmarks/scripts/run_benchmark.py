import json
import time
import csv
import os
import urllib.request
from datetime import datetime

RESULTS_DIR = "/Users/kartik/workspace/agent-infra/benchmark_results"
RESULTS_CSV = os.path.join(RESULTS_DIR, "results.csv")

PROMPT = "I am building an MSME agent platform for small businesses in India. The platform needs to handle document processing (invoices, GST returns), provide business insights, and connect MSMEs with relevant government schemes. Design the system architecture - what services, databases, APIs, and infrastructure would you recommend? Consider scalability, cost-effectiveness for a startup, and the Indian market context. Think step by step."

def ensure_results_dir():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if not os.path.exists(RESULTS_CSV):
        with open(RESULTS_CSV, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "backend", "model", "prompt_tokens", "prompt_time_s", "prompt_tok_s", "gen_tokens", "gen_time_s", "gen_tok_s", "wall_time_s", "prompt_preview"])

def save_result(backend, model, prompt_tokens, prompt_time, gen_tokens, gen_time, wall_time):
    with open(RESULTS_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.now().isoformat(),
            backend, model,
            prompt_tokens, f"{prompt_time:.1f}",
            f"{prompt_tokens/prompt_time:.1f}" if prompt_time > 0 else "N/A",
            gen_tokens, f"{gen_time:.1f}",
            f"{gen_tokens/gen_time:.1f}" if gen_time > 0 else "N/A",
            f"{wall_time:.1f}",
            PROMPT[:100]
        ])

def save_response(backend, model, response_text):
    filename = f"{backend}_{model}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    filename = filename.replace(":", "_").replace("/", "_")
    filepath = os.path.join(RESULTS_DIR, filename)
    with open(filepath, "w") as f:
        f.write(f"Backend: {backend}\nModel: {model}\n")
        f.write(f"Prompt: {PROMPT}\n")
        f.write(f"{'='*80}\n\n")
        f.write(response_text)
    print(f"Response saved: {filepath}")

def benchmark_ollama():
    model = "deepseek-r1:70b-llama-distill-q8_0"
    print("=== OLLAMA BENCHMARK ===")
    data = json.dumps({
        "model": model,
        "prompt": PROMPT,
        "stream": False
    }).encode()

    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=data,
        headers={"Content-Type": "application/json"}
    )

    start = time.time()
    with urllib.request.urlopen(req, timeout=600) as resp:
        d = json.loads(resp.read())
    wall = time.time() - start

    pt = d.get("prompt_eval_count", 0)
    pd = d.get("prompt_eval_duration", 1) / 1e9
    gt = d.get("eval_count", 0)
    gd = d.get("eval_duration", 1) / 1e9

    print(f"Prompt: {pt} tokens in {pd:.1f}s ({pt/pd:.1f} tok/s)")
    print(f"Generation: {gt} tokens in {gd:.1f}s ({gt/gd:.1f} tok/s)")
    print(f"Wall time: {wall:.1f}s")

    save_result("ollama", model, pt, pd, gt, gd, wall)
    save_response("ollama", model, d.get("response", ""))


def benchmark_lmstudio():
    model = "deepseek-r1-distill-llama-70b@8bit"
    print("\n=== LM STUDIO BENCHMARK ===")
    data = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "stream": False
    }).encode()

    req = urllib.request.Request(
        "http://127.0.0.1:1234/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"}
    )

    start = time.time()
    with urllib.request.urlopen(req, timeout=600) as resp:
        d = json.loads(resp.read())
    wall = time.time() - start

    usage = d.get("usage", {})
    pt = usage.get("prompt_tokens", 0)
    gt = usage.get("completion_tokens", 0)

    print(f"Prompt tokens: {pt}")
    print(f"Completion tokens: {gt}")
    if gt > 0 and wall > 0:
        print(f"Approx generation speed: {gt/wall:.1f} tok/s (includes prompt)")
    print(f"Wall time: {wall:.1f}s")

    save_result("lmstudio", model, pt, 0, gt, wall, wall)

    response_text = d.get("choices", [{}])[0].get("message", {}).get("content", "")
    save_response("lmstudio", model, response_text)


if __name__ == "__main__":
    ensure_results_dir()
    benchmark_ollama()
    benchmark_lmstudio()
