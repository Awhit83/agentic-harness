# Project: Agentic Harness

A local-first AI agent harness with 3-tier memory (episodic/semantic/working),
LangGraph guardrail loop, local LLM inference via llama.cpp (Vulkan, multi-GPU,
RPC-split), and MCP tool integrations (Context7 docs, Playwright browser).

**Repository:** https://github.com/Awhit83/agentic-harness
**Author:** Awhit83
**Built with:** opencode (https://opencode.ai) — AI-assisted engineering
**Architecture guidance:** sonnect

---

## Hardware

| Component | Spec |
|-----------|------|
| Local GPU 1 | AMD RX 580 8GB (Polaris) — Vulkan |
| Local GPU 2 | AMD FirePro W7100 8GB (Tonga) — Vulkan |
| Home server | HP ProLiant DL360 Gen9, 16GB (Phase 4 — BLOCKED) |
| LLM runtime | llama.cpp via Vulkan backend |
| OS | Fedora, kernel 7.2 rc |

The two local GPUs provide 16GB combined VRAM for local-inference mode.
Phase 4 (network RPC split) will add the home server's GPU for ~32GB total,
enabling larger models like Qwopus3.6-35B-A3B.

---

## Architecture

```
User Input
    │
    ▼
┌──────────────────────────────────────────────────┐
│             CLI Entrypoint (Phase 11)             │
│  ./scripts/harness chat --session-id --message   │
└──────────────────────┬───────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────┐
│           Working Memory Assembly (Phase 8)       │
│  build_context(session_id, message):              │
│    • system prompt                                │
│    • top-k semantic recalls (sqlite-vec)          │
│    • last N turns from session (episodic SQLite)  │
└──────────────────────┬───────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────┐
│         LangGraph Guardrail Loop (Phase 9)        │
│                                                   │
│  ┌──────┐    ┌──────┐    ┌─────────┐    ┌───────┐│
│  │ PLAN │───▶│ ACT  │───▶│ OBSERVE │───▶│ CHECK ││
│  └──────┘    └──────┘    └─────────┘    └───────┘│
│       │          │            │              │     │
│       ▼          ▼            ▼              ▼     │
│  pre_iteration  pre_tool_call  post_tool_call  +1  │
│  (cap)          (schema,       (repetition     iter │
│                  allowlist,     detector)            │
│                  rate-limit)                        │
│                                       │             │
│                              pre_finish (evidence   │
│                               gate)                 │
│                              on_stuck (uncertainty  │
│                               surfacing)            │
└──────────────────────┬───────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────┐
│              Memory Stores (Phases 5-7)           │
│                                                   │
│  ┌────────────────┐  ┌────────────────────────┐  │
│  │  Episodic       │  │  Semantic              │  │
│  │  (SQLite)       │  │  (sqlite-vec vector DB)│  │
│  │  sessions/      │  │  facts + embeddings    │  │
│  │  turns table    │  │  search_memory()       │  │
│  │  recall_session │  │  remember() promotion  │  │
│  └────────────────┘  └────────────────────────┘  │
│                                                   │
│  Tools: search_memory, remember, context7_lookup, │
│         browser_navigate, llm_generate             │
└──────────────────────┬───────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────┐
│            LLM Inference (Phases 2-4)             │
│  llama-server /v1/chat/completions                │
│  • Single GPU (Phase 2)                          │
│  • Local 2-GPU split (Phase 3)                   │
│  • Network RPC split (Phase 4 — BLOCKED)         │
└──────────────────────────────────────────────────┘
```

---

## Memory System (3-Tier)

### 1. Working Memory (`src/harness/memory/working.py`)
Assembled each turn by `build_context()`:
- System prompt
- Top-k semantic memory recalls relevant to the current message
- Last N episodic turns from the current session (enables resume-by-session-id)
- Deterministic: same inputs yield same context every time

### 2. Episodic Memory (`src/harness/memory/episodic.py`)
SQLite-backed chronological log of every interaction:
- `sessions` table: session id + creation time
- `turns` table: session_id, turn_index, role (user/assistant), content, timestamp
- `recall_session(session_id)`: returns exact ordered transcript
- No summarization, no lossy transforms — it stays a dumb log

### 3. Semantic Memory (`src/harness/memory/semantic.py`)
Vector store using sqlite-vec extension (no separate service):
- `facts` table: fact text, tags, source_episodic_id, timestamp
- `vec_facts` virtual table: embedding vectors for similarity search
- `search_memory(query_embedding, k)`: ranked results by cosine distance
- Facts are written only via explicit agent tool call `remember()` — no silent auto-promotion

### Promotion Flow
```
Session turn → episodic log
    → agent decides "this is worth remembering"
    → calls remember(fact, tags)
    → fact + embedding stored in semantic store with source_episodic_id link
    → per-session cap prevents memory spam
```

---

## Guardrail Hook Registry (`src/harness/loop/hooks.py`)

All hooks are pure functions — state in, decision out. No I/O, no mutation.

| Hook | Trigger | What it does |
|------|---------|-------------|
| `pre_iteration` | Every loop start | Enforces max-iteration cap. Blocks if exceeded. |
| `pre_tool_call` | Before any tool execution | Validates tool name against schema, checks required args, enforces domain allowlist (browser tool), enforces per-tool rate limit. |
| `post_tool_call` | After successful tool execution | Hashes action+args+result, feeds repetition detector. If last N hashes are identical (N = repetition_window), halts loop as stuck. |
| `pre_finish` | Before loop exits with "done" | Safe-outputs gate: claim must cite evidence present in observed_results. Rejects fabricated claims. |
| `on_stuck` | Iteration cap or repetition trip | Produces honest "unable to complete — please advise" message. Never fabricates success. |

---

## MCP Integrations (`src/harness/mcp/client.py`)

- **Context7** (`npx context7-mcp`): Documentation lookup for 700+ libraries. Tool: `context7_lookup(query, library_name)`.
- **Playwright MCP** (`npx @playwright/mcp`): Browser automation via accessibility tree. Tool: `browser_navigate(url)`, constrained by domain allowlist.

Adding a new MCP tool: add schema to `TOOL_SCHEMAS`, add handler in `make_executor()`, add config function in `mcp/client.py`.

---

## Inference Stack (`src/harness/inference/client.py`)

- `ChatClient`: thin HTTP wrapper around llama-server's `/v1/chat/completions` endpoint
- `wait_for_ready()`: polls `/health` then sends a real 1-token completion (llama-server can report healthy while still warming up internally)
- `start_server_if_needed()`: starts llama-server on demand if not already running
- `EmbeddingClient` (in `src/harness/memory/embeddings.py`): analogous client for `/v1/embeddings`

### GPU Configurations

| Mode | Command | VRAM Used |
|------|---------|-----------|
| Single GPU (RX 580) | `llama-server -m model.gguf -ngl 99` | ~7.5GB |
| Single GPU (FirePro) | `llama-server -m model.gguf -ngl 99` with `--list-devices` to select | ~7.5GB |
| Local 2-GPU split | `llama-server -m model.gguf -sm layer` | 16GB combined |
| Network RPC split | `llama-server --rpc server:port ...` | ~32GB combined |

---

## Phase Status

| Phase | Description | Status | Key Files |
|-------|-------------|--------|-----------|
| 0 | Environment baseline, doctor.sh, venv | Done | `scripts/doctor.sh` |
| 1 | Model selection & acquisition | Done | `MODELS.md` |
| 2 | Single-GPU llama.cpp serving | Done | |
| 3 | Local 2-GPU split | Done | |
| 4 | Network RPC split (home server) | **Blocked** | Server GPU absent from PCI bus |
| 5 | Episodic memory store | Done | `src/harness/memory/episodic.py` |
| 6 | Semantic memory store (sqlite-vec) | Done | `src/harness/memory/semantic.py` |
| 7 | Explicit promotion tool (remember) | Done | `src/harness/memory/promotion.py` |
| 8 | Working memory assembly | Done | `src/harness/memory/working.py` |
| 9 | LangGraph loop + hook registry | Done | `src/harness/loop/{hooks,loop}.py` |
| 10 | MCP integrations (Context7 + Playwright) | Done | `src/harness/mcp/client.py` |
| 11 | CLI entrypoint / orchestrator | Done | `src/harness/cli.py`, `scripts/harness` |
| 12 | End-to-end multi-session recall | Done | `tests/test_e2e_recall.py` |
| 13 | Guardrail stress test | Done | `tests/test_guardrail_stress.py` |
| 14 | Memory backup & restore | Done | `scripts/{backup,restore}.sh` |
| 15 | Astro dashboard (read-only UI) | Done | `dashboard/` |
| 16 | Docs & handoff | Done | `README.md`, `Project.md`, `AGENTS.md` |

---

## Test Suite

86 tests total (78 fast hermetic + 8 server-dependent).

```bash
# Fast tests (no external servers needed)
source .venv/bin/activate
python -m pytest --ignore=tests/test_cli.py --ignore=tests/test_mcp.py -q

# Full suite (starts real llama-server instances)
python -m pytest -q

# Run twice per Phase DoD
python -m pytest -q && python -m pytest -q
```

**Testing philosophy:** Every phase must pass its test suite TWICE before being
considered done. Tests exercise real inference, real MCP tools, and real
SQLite — no mocks for critical paths. The pre_finish evidence gate is a core
safety invariant and must never be weakened.

---

## Project Layout

```
~/Llama/ai-harness/
├── dashboard/              # Astro read-only UI
│   └── src/
│       ├── layouts/        # Main page layout (dark theme)
│       ├── lib/db.ts       # Read-only DB access layer
│       └── pages/
│           ├── index.astro         # Session list
│           ├── session/[id].astro  # Transcript viewer
│           ├── memory.astro        # Semantic memory browser
│           └── logs.astro          # Guardrail activity log
├── models/                 # GGUF files (gitignored)
├── scripts/
│   ├── backup.sh           # DB snapshot to timestamped archive
│   ├── doctor.sh           # Prerequisites check
│   ├── harness             # CLI wrapper for python -m harness.cli
│   ├── restore.sh          # Restore DB from archive
│   └── smoke_test_*.sh     # GPU smoke tests
├── src/harness/
│   ├── cli.py              # CLI entrypoint, wiring
│   ├── inference/client.py # ChatClient (llama-server HTTP)
│   ├── loop/
│   │   ├── hooks.py        # Guardrail hook registry (5 hooks)
│   │   └── loop.py         # LangGraph StateGraph
│   ├── memory/
│   │   ├── embeddings.py   # EmbeddingClient
│   │   ├── episodic.py     # SQLite session/turn log
│   │   ├── promotion.py    # remember() tool with cap
│   │   ├── semantic.py     # sqlite-vec vector store
│   │   └── working.py      # build_context() assembly
│   └── mcp/client.py       # MCP subprocess client
├── tests/
│   ├── test_backup_restore.py
│   ├── test_cli.py
│   ├── test_dashboard.py
│   ├── test_e2e_recall.py
│   ├── test_episodic.py
│   ├── test_guardrail_stress.py
│   ├── test_hooks.py
│   ├── test_loop.py
│   ├── test_mcp.py
│   ├── test_placeholder.py
│   ├── test_promotion.py
│   ├── test_semantic.py
│   └── test_working.py
├── AGENTS.md               # Instructions for AI agents
├── MODELS.md               # Model selection documentation
├── Project.md               # This file — project overview
├── README.md               # Quick-start guide
├── requirements.txt         # Python dependencies
└── pytest.ini               # pytest configuration
```

---

## Philosophy

**Simple, robust, don't get too smart for your britches.**

- No unnecessary abstractions. Each module does one thing.
- Tests pass twice before a phase is considered done.
- The pre_finish evidence gate is never weakened — all completion claims
  must be grounded in observed tool results.
- Explicit promotion (agent calls `remember()`) beats silent auto-promotion.
- When stuck, surface uncertainty honestly rather than fabricating success.

---

## Known Blockers

### Phase 4: Home Server GPU

The HP ProLiant DL360 Gen9's AMD GPU is absent from the PCI bus (confirmed
via SSH dmesg/lspci: only Matrox iLO VGA + HP Smart Array present; all riser
PCIe root ports empty). Likely a physical seating/power/riser compatibility
issue in the 1U chassis. User is inspecting physically.

**Fallback:** Local-only mode (2 GPUs, 16GB VRAM) works for Ornith-1.0-9B.
Production model (Qwopus3.6-35B-A3B) requires the home server's GPU.
