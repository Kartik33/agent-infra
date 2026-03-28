# Model Research & Benchmarks

## Context
Researching local models for a multi-agent system (Coder + Thinker) on Mac Studio M3 Ultra (512GB RAM, 4TB HDD). Goal is dynamic model selection - the worker picks the right model per task.

## Key Insight: Prompt Processing Speed
| Model Size | Prompt Processing | Generation |
|-----------|------------------|------------|
| ~12B | ~1100 tok/s | ~40 tok/s |
| ~70B | ~130 tok/s | ~10 tok/s |

Small models preprocess 8x faster. Use them to read/filter large contexts before passing to big models.

## Verified Model Specs (March 2026)

### Small (8-14B)
| Model | Params | Context | Tool Calling | Q8 RAM | Best At |
|-------|--------|---------|-------------|--------|---------|
| Phi-4 14B | 14B | 16K | No | ~15GB | Math, reasoning |
| Qwen 3 14B | 14.8B | 32K (128K YaRN) | Yes | ~15GB | All-rounder |
| DeepSeek R1 14B Distill | 14B | 128K (32K rec.) | No | ~15GB | Chain-of-thought |
| Gemma 3 12B | 12B | 128K | Yes | ~13GB | Vision, multilingual |

### Medium (24-36B)
| Model | Params | Context | Tool Calling | Q8 RAM | Best At |
|-------|--------|---------|-------------|--------|---------|
| Seed OSS 36B | 36B | **512K** | Yes | ~38GB | Long context, coding, math |
| Qwen 3 32B | 32.8B | 32K (128K YaRN) | Yes | ~34GB | All-rounder |
| QwQ 32B | 32.5B | 40K (128K YaRN) | Yes | ~34GB | Reasoning |
| DeepSeek R1 32B Distill | 33B | 128K (32K rec.) | No | ~34GB | Deep reasoning |
| Gemma 3 27B | 27B | 128K | Yes | ~29GB | Vision, multilingual |
| Command R+ 35B (Cohere) | 35B | 128K | **Best in class** | ~38GB | Tool calling, RAG |
| Mistral Small 3.1 24B | 24B | 32K | Very reliable | ~26GB | Structured output, tools |
| Yi-1.5 34B | 34B | 128K | Yes | ~36GB | Competitive with 70B |

### Large (70-80B)
| Model | Params | Context | Tool Calling | RAM | Speed | Status |
|-------|--------|---------|-------------|-----|-------|--------|
| Qwen 3 Coder Next 80B | 80B | 128K+ | Yes | ~80GB Q8 | ~10 tok/s | Installed (LM Studio) |
| DeepSeek R1 70B Q8 | 70B | 128K | No | ~75GB Q8 | 9.0 tok/s | Installed (Ollama) |
| Llama 3.3 70B | 70B | 128K | Yes | ~42GB Q4 | 14.4 tok/s | Installed (Ollama) |
| DeepSeek V3 671B MoE | 671B (37B active) | 128K | Yes | ~350GB Q4 | ~5 tok/s | Nuclear option |

## Models We Might Be Missing
| Model | Params | Context | Tool Calling | Why Consider |
|-------|--------|---------|-------------|-------------|
| Command R+ 35B (Cohere) | 35B | 128K | Best in class | Purpose-built for tool calling and RAG |
| Mistral Small 3.1 24B | 24B | 32K | Very reliable | Best structured output at this size |
| Codestral 22B (Mistral) | 22B | 32K | Yes | Dedicated coding model |
| Yi-1.5 34B (01.AI) | 34B | 128K | Yes | Competitive with 70B at half size |

## Benchmark Results

### Ollama vs LM Studio (DeepSeek R1 70B Q8, same model)

**Speed:**
| Task | Ollama tok/s | LM Studio tok/s | Ollama Wall | LM Studio Wall |
|------|-------------|----------------|-------------|----------------|
| Architecture | 9.0 | 8.8 | 195s | 171s |
| Summarize | 9.0 | 8.8 | 61s | 83s |
| Debug | 9.0 | 8.8 | 98s | 188s |

**Quality:** Equivalent. Both produce good responses. LM Studio separates reasoning tokens from response tokens (nice for visibility).

**Decision:** Ollama (slightly faster generation, CLI native, auto model management).

**Sampling params used:** temperature=0.8, top_k=100, top_p=0, repeat_penalty=1.1

### Llama 3.3 70B (Ollama)
- 14.4 tok/s generation (faster than DeepSeek R1, but Q4 vs Q8)

### Qwen 3 Coder 480B MoE (Ollama)
- 23 tok/s generation, 126 tok/s prompt processing
- 333GB RAM, 60B active params per token
- Best coding model available locally

## Recommended Roles
| Role | Primary | Fast Fallback |
|------|---------|---------------|
| Worker/Coder | Qwen 3 Coder Next 80B | Seed OSS 36B or Qwen 3 32B |
| Thinker | DeepSeek R1 70B Q8 | QwQ 32B |
| Tool Calling | Command R+ 35B | Mistral Small 24B |
| Preprocessing | Qwen 3 14B | Gemma 3 12B |
| Nuclear | DeepSeek V3 671B | - |

## Next Steps
1. Download remaining models for full benchmark
2. Run benchmark suite (3 task types) across all models
3. Rank by quality + speed per task type
4. Finalize model assignments for multi-agent system
