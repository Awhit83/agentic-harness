# AI Harness

Local AI agent with 3-tier memory (episodic/semantic/working), LangGraph
guardrail loop, local LLM inference via llama.cpp, and MCP integrations.

## Prerequisites

- **Python** 3.12+ (tested 3.14)
- **llama.cpp** on PATH with `llama-server`, Vulkan backend
- **Node.js** 20+ (for Astro dashboard)
- **2 local GPUs** with Vulkan support (RX 580 8GB + FirePro W7100 8GB)
- **~7GB free disk** for models (see MODELS.md)

## Setup

```bash
git clone <this-repo> ~/Llama/ai-harness
cd ~/Llama/ai-harness

# Python venv + deps
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Environment config (optional — only needed for MCP integrations)
cp .env.example .env
# Edit .env with your Context7 API token, etc.

# Models — download from Hugging Face (see MODELS.md for exact URLs):
# Ornith-1.0-9B-Q5_K_M.gguf (chat model)
# embeddinggemma-300M-Q8_0.gguf (embedding model)
# Place in models/

# Dashboard (optional)
cd dashboard && npm install && cd ..
```

## Running

### One-shot chat turn

```bash
./scripts/harness chat --session-id my-session --message "Hello!"
```

Requires llama-server instances running on the default ports. Start them:

```bash
llama-server -m models/ornith-1.0-9b-Q5_K_M.gguf --host 127.0.0.1 --port 8080
llama-server -m models/embeddinggemma-300M-Q8_0.gguf --embedding --host 127.0.0.1 --port 8099
```

Resume a session by reusing the same `--session-id`:

```bash
./scripts/harness chat --session-id my-session --message "What did I say before?"
```

### Tests

```bash
source .venv/bin/activate
python -m pytest -q
```

Every phase must pass its test suite **twice** before moving on. Tests that
start real llama-server instances (test_cli.py, test_mcp.py) need the models
present; the rest are hermetic and run in <1s.

## Architecture

```
src/harness/
  cli.py              — CLI entrypoint, wires everything
  inference/client.py — ChatClient (llama-server HTTP wrapper)
  loop/
    hooks.py          — Guardrail hook registry (5 hook points)
    loop.py           — LangGraph StateGraph (plan→act→observe→check)
  memory/
    episodic.py       — SQLite session/turn log
    semantic.py       — sqlite-vec vector store
    working.py        — build_context() assembly
    embeddings.py     — EmbeddingClient (llama-server embedding wrapper)
    promotion.py      — remember() tool, per-session cap
  mcp/
    client.py         — MCP subprocess client (Context7, playwright-mcp)
```

## Memory System (3-tier)

1. **Working memory** — session context assembled per-turn by `build_context()`:
   system prompt + top-k semantic recalls + last N episodic turns from the
   same session (enables resume-by-session-id).

2. **Episodic memory** — SQLite: every user and assistant turn is logged to
   `turns` table, indexed by `session_id`. `recall_session()` returns the
   exact transcript. No summarization, no lossy transforms.

3. **Semantic memory** — sqlite-vec vector store. Facts are inserted via the
   explicit `remember(fact, tags)` tool (agent must call it — no silent
   auto-promotion). `search_memory(query, k)` returns ranked results.

### Promotion flow

```
Session turn → episodic log → agent decides "this is worth remembering"
→ calls remember() → fact stored in semantic store with source_episodic_id
```

## Adding MCP Tools

1. Add the tool schema to `TOOL_SCHEMAS` in `src/harness/cli.py`
2. Add a handler in `make_executor()` in the same file
3. Add the MCP config (host/command) to `src/harness/mcp/client.py`
4. Wire the tool call in the executor using `McpClient(mcp_config())`

Example — the existing `context7_lookup` handler:

```python
if tool_name == "context7_lookup":
    async def _lookup():
        async with McpClient(context7_config()) as client:
            return str(await client.call_tool("resolve-library-id", {...}))
    return asyncio.run(_lookup())
```

## Changing GPU Split

Edit the llama-server command line flags:

- **Single GPU**: `llama-server -m model.gguf -ngl 99`
- **Local 2-GPU split**: `llama-server -m model.gguf -sm layer -ngl 50`
  (llama.cpp distributes layers across all visible Vulkan devices)
- **Network RPC split** (home server): Start `rpc-server` on the remote host,
  then this machine connects via `--rpc <host>:<port>`. See Phase 4 docs.

Verify with `--list-devices` or check GPU utilization during inference.

## Backup & Restore

```bash
# Backup episodic + semantic DBs to a timestamped archive
./scripts/backup.sh

# Restore from a specific archive
./scripts/restore.sh backups/harness-backup-20260704T120000Z.tar.gz

# Custom paths
./scripts/backup.sh \
  --episodic-db /path/to/harness.db \
  --semantic-db /path/to/semantic.db \
  --backup-dir /path/to/backups

./scripts/restore.sh /path/to/backup.tar.gz \
  --episodic-db /path/to/new/harness.db \
  --semantic-db /path/to/new/semantic.db
```

Scheduled backup via cron (manual trigger is the v1 pattern):

```cron
0 3 * * * cd ~/Llama/ai-harness && ./scripts/backup.sh
```

## Dashboard

Read-only Astro dashboard for browsing sessions, memory, and guardrail logs.

```bash
cd dashboard
npm install          # first time only
HARNESS_DB_PATH=../data/harness.db \
HARNESS_SEMANTIC_DB_PATH=../data/semantic.db \
npx astro dev --port 4321
```

Then open http://localhost:4321.

Pages:
- `/` — session list with turn counts
- `/session/:id` — transcript viewer
- `/memory` — semantic memory browser (facts + tags + source)
- `/logs` — guardrail/loop activity log

## Guardrails

The LangGraph loop enforces 5 hook points:

| Hook | What it prevents |
|------|-----------------|
| `pre_iteration` | Infinite loops (max-iteration cap) |
| `pre_tool_call` | Unknown tools, missing args, disallowed domains, rate-limit abuse |
| `post_tool_call` | Repetition (same action+result N times in a row) |
| `pre_finish` | Fabricated "done" claims (evidence must match observed results) |
| `on_stuck` | Silent failure — surfaces an honest "uncertain" message |

## Design Philosophy

**Simple, robust, don't get too smart for your britches.**

- No unnecessary abstractions. Each module does one thing.
- Tests pass twice before a phase is considered done.
- The pre_finish evidence gate is never weakened — all completion claims
  must be grounded in observed tool results.
- Explicit promotion (agent calls `remember()`) beats silent auto-promotion.

## Project Layout

```
dashboard/       — Astro read-only UI
models/          — GGUF model files (gitignored)
scripts/
  backup.sh      — DB snapshot to timestamped archive
  doctor.sh      — Prerequisites check
  harness        — CLI wrapper for python -m harness.cli
  restore.sh     — Restore DB from archive
src/harness/     — Python package
tests/           — pytest suite
```
