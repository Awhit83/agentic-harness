# Model Selections

## Chat / agent model (Phase 1)
- **Repo:** Jackrong/Qwopus3.6-35B-A3B-Coder-MTP-GGUF
- **Base model:** Jackrong/Qwopus3.6-35B-A3B-v1
- **Architecture:** Qwen3.6 MoE, 35B total params, ~3B active per token (A3B)
- **License:** Apache-2.0
- **Why chosen:** MoE keeps active compute/VRAM low despite large total param count; coder/agent/tool-use tuned; MTP (multi-token prediction) for faster generation; fits our constrained 8+8+16GB VRAM better than a 35B dense model.
- **Quantization:** TBD during Phase 1 acquisition (target Q4_K_M or Q5_K_M depending on measured VRAM headroom after context allocation)
- **Source:** https://huggingface.co/Jackrong/Qwopus3.6-35B-A3B-Coder-MTP-GGUF
- **Status:** selected, not yet downloaded

## Embedding model (Phase 6 - semantic memory)
- TBD — to be selected during Phase 1, must be llama.cpp `--embedding` compatible GGUF.
