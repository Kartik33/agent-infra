# Multi-Agent System: Coder + Thinker

## Context
Building a local multi-agent system where a Coder agent (with tool calling) handles coding tasks and can call a Thinker agent (deep reasoning) when it needs planning or analysis. Both run on Mac Studio M3 Ultra (512GB) via Ollama. User interacts only with the Coder (worker) - the Thinker is called automatically or on request.

## Architecture

```
Kartik (CLI)
  ↓
Coder Agent (Qwen 3 72B Q8, ~75GB, ~10 tok/s)
  ├── Reads/writes files
  ├── Runs bash commands
  ├── Handles simple tasks directly
  ├── Calls Thinker when:
  │   - User says "think about this"
  │   - Complex architecture decision needed
  │   - Bug is hard to diagnose
  │   - Planning a multi-step approach
  ↓
Thinker Agent (DeepSeek R1 70B Q8, ~75GB, ~10 tok/s)
  ├── Chain-of-thought reasoning
  ├── Returns analysis to Coder
  └── No tool calling (pure reasoning)

Total RAM: ~150GB / 512GB available
```

## Models

| Role | Model | Ollama ID | RAM | Speed |
|------|-------|-----------|-----|-------|
| Coder | Qwen 3 Coder Next 80B (8-bit) | `qwen3-coder-next-8bit` (LM Studio) | ~80GB | ~10-15 tok/s |
| Thinker | DeepSeek R1 70B Q8 | `deepseek-r1:70b-llama-distill-q8_0` (Ollama) | ~75GB | ~10 tok/s |

## Inference Backend: TBD (Ollama vs LM Studio)

Benchmark in progress. Both expose OpenAI-compatible APIs. LM Studio has MLX backend (potentially 20-30% faster on Apple Silicon). The framework code works with either - just change the base URL in config.py.

- **Ollama:** `http://localhost:11434/v1`
- **LM Studio:** `http://localhost:1234/v1`

Decision after benchmark results.

## Framework: LangGraph

**Why LangGraph:**
- Fully open source (MIT license), no paid tiers
- Production-grade with LTS support
- Best tool calling reliability with local models (14B+)
- Native agent-to-agent communication via graph state
- Works with both Ollama and LM Studio via OpenAI-compatible API
- Python-based, active maintenance through 2026

## Implementation

### File Structure
```
/Users/kartik/workspace/agent-infra/
├── agents/
│   ├── coder.py          # Coder agent with tools
│   ├── thinker.py        # Thinker agent (reasoning only)
│   └── tools.py          # File read/write, bash execution tools
├── orchestrator.py        # Main graph: routes between coder + thinker
├── cli.py                # CLI interface (what Kartik interacts with)
├── config.py             # Model names, Ollama URLs, settings
├── requirements.txt      # langgraph, langchain-ollama
└── docs/
    └── PROJECT.md
```

### Key Components

**1. config.py**
```python
OLLAMA_BASE_URL = "http://localhost:11434"
CODER_MODEL = "qwen3-coder-next-8bit"  # via LM Studio
CODER_BASE_URL = "http://localhost:1234/v1"
THINKER_MODEL = "deepseek-r1:70b-llama-distill-q8_0"
```

**2. tools.py** - Define tools the Coder can use:
- `read_file(path)` - read file contents
- `write_file(path, content)` - write/create file
- `edit_file(path, old, new)` - search and replace
- `run_bash(command)` - execute shell command
- `ask_thinker(question)` - call the Thinker agent

**3. coder.py** - LangGraph agent with tools bound:
- Uses `ChatOllama(model=CODER_MODEL)`
- All tools from tools.py bound to the LLM
- `ask_thinker` is just another tool - Coder decides when to use it

**4. thinker.py** - Simple chain (no tools):
- Uses `ChatOllama(model=THINKER_MODEL)`
- Takes a question, returns detailed reasoning
- No graph needed, just a simple invoke

**5. orchestrator.py** - LangGraph StateGraph:
```
START → Coder → [tool calls] → Coder → ...
                    ↓
              ask_thinker tool
                    ↓
              Thinker responds
                    ↓
              Back to Coder
```

**6. cli.py** - Simple REPL:
- User types message
- Passes to orchestrator
- Streams response
- Shows when Thinker is being consulted

### How ask_thinker Works

The Thinker is exposed to the Coder as a **tool**. The Coder calls it like any other tool:

```python
@tool
def ask_thinker(question: str) -> str:
    """Ask the reasoning model to think deeply about a problem.
    Use this when you need to plan, analyze architecture,
    debug complex issues, or make design decisions."""
    response = thinker_llm.invoke(question)
    return response.content
```

The Coder naturally decides when to use it based on the tool description.

## Setup Steps

1. Pull models:
   ```bash
   ollama pull qwen3:72b-q8_0
   # deepseek-r1:70b-llama-distill-q8_0 already downloading
   ```

2. Create project:
   ```bash
   cd ~/workspace/agent-infra
   uv init --python 3.12
   uv add langgraph langchain-ollama langchain-core
   ```

3. Implement files in order:
   - config.py (simplest)
   - tools.py (file/bash tools)
   - thinker.py (simple reasoning chain)
   - coder.py (LangGraph agent with tools)
   - orchestrator.py (ties it together)
   - cli.py (user interface)

4. Test incrementally:
   - Test thinker alone: `python thinker.py "explain X"`
   - Test coder with basic tools: `python coder.py "read file X"`
   - Test coder calling thinker: `python coder.py "think about how to structure X"`
   - Test full CLI: `python cli.py`

## Verification

1. `python cli.py` starts and accepts input
2. "Read the file at ~/workspace/README.md" → Coder reads and summarizes
3. "Create a hello world Python script" → Coder writes file
4. "Think about the best database for an MSME app" → Coder calls Thinker, gets detailed analysis
5. Both models visible in `ollama ps` simultaneously
6. Total RAM usage under 200GB

## Dependencies
- Python 3.12
- langgraph >= 1.0
- langchain-ollama
- langchain-core
- Ollama running with both models
