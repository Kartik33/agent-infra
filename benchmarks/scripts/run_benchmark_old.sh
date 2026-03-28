#!/bin/bash

# Benchmark Ollama vs LM Studio
PROMPT="Write a Python function that reads a CSV file and returns the top 5 rows sorted by a given column. Include error handling and type hints. Explain your implementation step by step."

echo "=== OLLAMA BENCHMARK ==="
curl -s http://localhost:11434/api/generate \
  -H "Content-Type: application/json" \
  -d "$(python3 -c "import json; print(json.dumps({'model':'deepseek-r1:70b-llama-distill-q8_0','prompt':'$PROMPT','stream':False}))")" \
  | python3 << 'PYEOF'
import sys, json
d = json.load(sys.stdin)
pt = d.get("prompt_eval_count", 0)
pd = d.get("prompt_eval_duration", 1) / 1e9
gt = d.get("eval_count", 0)
gd = d.get("eval_duration", 1) / 1e9
print(f"Prompt: {pt} tokens in {pd:.1f}s ({pt/pd:.1f} tok/s)")
print(f"Generation: {gt} tokens in {gd:.1f}s ({gt/gd:.1f} tok/s)")
print(f"Total: {d.get('total_duration', 0)/1e9:.1f}s")
PYEOF

echo ""
echo "=== LM STUDIO BENCHMARK ==="
START=$(python3 -c "import time; print(int(time.time()*1000))")
curl -s http://127.0.0.1:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "$(python3 -c "import json; print(json.dumps({'model':'deepseek-r1-distill-llama-70b','messages':[{'role':'user','content':'$PROMPT'}],'stream':False}))")" \
  | python3 << 'PYEOF'
import sys, json
d = json.load(sys.stdin)
usage = d.get("usage", {})
print(f"Prompt tokens: {usage.get('prompt_tokens', 0)}")
print(f"Completion tokens: {usage.get('completion_tokens', 0)}")
print(f"Total tokens: {usage.get('total_tokens', 0)}")
PYEOF
END=$(python3 -c "import time; print(int(time.time()*1000))")
ELAPSED=$((END - START))
echo "Wall time: ${ELAPSED}ms"
