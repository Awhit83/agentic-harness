# Model Selections

## Small chat model for Phases 1-3 (single/dual local GPU testing)
- **Repo:** deepreinforce-ai/Ornith-1.0-9B-GGUF
- **Quantization:** Q5_K_M (6,467,969,472 bytes, verified exact match on download)
- **License:** MIT
- **Context length:** 262,144
- **Tool/function calling:** yes (Qwen-style `<tool_call>` chat template)
- **Why chosen:** fits comfortably in a single 8GB local GPU with headroom for context; used to validate Phases 1-3 (single-GPU serving, local 2-GPU split) before the full-size production model is brought online in Phase 4.
- **Source:** https://huggingface.co/deepreinforce-ai/Ornith-1.0-9B-GGUF
- **Local path:** models/ornith-1.0-9b-Q5_K_M.gguf
- **Status:** downloaded, verified — loaded via llama-server twice, valid chat completion both times (see Phase 1 test log)

## Production chat/agent model for Phase 4+ (full 3-GPU RPC split, ~32GB pool)
- **Repo:** Jackrong/Qwopus3.6-35B-A3B-Coder-MTP-GGUF
- **Base model:** Jackrong/Qwopus3.6-35B-A3B-v1
- **Architecture:** Qwen3.6 MoE, 35B total params, ~3B active per token (A3B)
- **License:** Apache-2.0
- **Why chosen:** MoE keeps active compute/VRAM low despite large total param count; coder/agent/tool-use tuned; MTP (multi-token prediction) for faster generation.
- **File sizes (verified via HF, follow-redirect content-length):**
  - Q4_K_S: 20,366,861,472 bytes (~19.0GB)
  - Q4_K_M: 21,713,462,432 bytes (~20.2GB)
  - Q5_K_M: 25,347,531,936 bytes (~23.6GB)
- **VRAM note:** local machine alone (RX 580 8GB + FirePro W7100 8GB = 16GB) cannot hold this model even at the smallest quant; requires the home server's 16GB (Phase 4 RPC split, ~32GB total pool) for full-model, no-CPU-offload operation.
- **Quantization decision:** deferred to Phase 4 acquisition, once the RPC pool is confirmed working — will re-check available headroom after context allocation before choosing Q4_K_S vs Q4_K_M.
- **Source:** https://huggingface.co/Jackrong/Qwopus3.6-35B-A3B-Coder-MTP-GGUF
- **Status:** selected, not yet downloaded (deferred to Phase 4)

## Embedding model (Phase 6 - semantic memory)
- **Repo:** ggml-org/embeddinggemma-300M-GGUF
- **Quantization:** Q8_0 (333,590,944 bytes, verified exact match on download)
- **Base model:** google/embeddinggemma-300M (Gemma license terms apply — not a fully permissive OSS license, review Gemma terms of use before any redistribution)
- **Why chosen:** published by ggml-org (the llama.cpp maintainers themselves) — guaranteed `--embedding` compatibility; highest download count (2.86M) among embedding GGUFs surveyed; tiny footprint, runs alongside the chat model without meaningfully affecting the VRAM budget.
- **Source:** https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF
- **Local path:** models/embeddinggemma-300M-Q8_0.gguf
- **Status:** downloaded, verified — loaded via llama-server twice with `--embedding`, valid embedding vector returned both times
