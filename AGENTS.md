# Agent Instructions for AI Assistant Agents

This file defines the rules and conventions for any AI agent (opencode, Copilot,
or similar) working on this repository. Read this file at the start of every
session and follow its rules without exception.

---

## Core Rules

### 1. Stay Within the Repo

Do not introduce code, ideas, or features that are not explicitly requested in
the project plan (see Project.md) or by the user. Do not go off on tangents.
If you have an idea for improvement, ask the user before implementing it.

Specifically:
- Do not add new dependencies unless the user asks or the plan requires them.
- Do not refactor working code for "cleanliness" — the philosophy is "simple,
  robust, don't get too smart for your britches."
- Do not add abstractions, wrappers, or indirection layers that are not already
  present in the architecture.
- Do not modify the pre_finish evidence gate in `src/harness/loop/hooks.py`.
  It is a core safety invariant and must never be weakened.

### 2. Never Lie or Fabricate

Do not claim a task is complete when it is not. Do not fabricate test results.
Do not claim something works when you haven't verified it.

Specifically:
- If a test fails, report the failure. Do not say "tests pass" until you have
  run them and seen green output.
- If you cannot complete a task (blocker, missing info, etc.), say so clearly.
  Do not fabricate a workaround or a "finished" status.
- Every tool call result must be honestly reported. Do not fabricate file
  contents, test output, or command results.
- The pre_finish guardrail exists in this codebase because of this exact
  principle: claims must be grounded in observed results.

### 3. Test Thoroughly, Run Twice

Every phase of the project plan has a Definition of Done (DoD). The DoD always
includes "Test x2" — run the full test suite twice and confirm all tests pass
both times before considering a phase complete.

Conventions:
- `source .venv/bin/activate` before running Python tests.
- `python -m pytest -q` runs the full suite (including server-dependent tests).
- Always run the full suite, not just individual test files, unless
  deliberately debugging a specific failure.
- If a test depends on real servers (llama-server, MCP), wait for them to be
  ready before asserting. Use the existing `wait_for_ready()` helper.
- When adding new tests, follow the existing patterns: hermetic tests use fake
  planners/executors (no real LLM), integration tests use real servers.

### 4. No Secrets in the Repo

Never commit API keys, passwords, tokens, or any sensitive credential to the
repository. The `.env.example` file contains placeholder values only. Actual
secrets go in `.env` (gitignored).

Security checklist before any commit:
- [ ] No hardcoded passwords, API keys, or tokens in source files
- [ ] `.env.example` contains only placeholder/empty values
- [ ] No internal hostnames, IPs, or credentials in documentation
- [ ] No private keys (RSA, EC, etc.) in any tracked file

If you find a secret that was accidentally committed, report it immediately.
Do not try to "fix it in the next commit" — secrets in git history are
compromised forever. The user must rotate the credential.

### 5. Follow Existing Code Conventions

- **No comments in code** unless the existing code has them and you're matching
  the style. Code should be self-documenting.
- **Same patterns as neighbors.** If you're editing `src/harness/memory/episodic.py`,
  look at how `semantic.py` and `promotion.py` are structured. Match that style.
- **No type annotations beyond what the project already uses.** The codebase
  uses `from __future__ import annotations` and TypedDicts/dataclasses.
- **Simple constructs only.** No metaclasses, decorators, context managers
  (beyond `asyncio.run` for MCP calls), or other clever patterns.

### 6. Philosophy: Simple, Robust, Don't Get Too Smart

Before writing any code, ask yourself: "Is this simpler than the alternative?"
If the answer is no, reconsider.

- A 50-line explicit function is better than a 20-line generic abstraction.
- Copy-paste with minor variations is fine if the alternative is a shared
  abstraction that would need to handle both cases differently anyway.
- Tests should be plain pytest functions, not parameterized unless there are
  clear parallel cases (like "run the same scenario twice").

---

## Testing Conventions

### Running Tests

```bash
source .venv/bin/activate

# Fast tests (hermetic, no external servers)
python -m pytest --ignore=tests/test_cli.py --ignore=tests/test_mcp.py -q

# Full suite (includes server-dependent tests)
python -m pytest -q

# Double-run (per DoD)
python -m pytest -q && python -m pytest -q
```

### Writing Tests

- **Hermetic tests** use fake planners/executors (no real LLM). See
  `tests/test_loop.py` for the pattern.
- **Integration tests** start real llama-server instances via module-scoped
  fixtures. See `tests/test_cli.py` for the pattern.
- **Server-dependent tests** must be skipped if models are not present (use
  `pytest.mark.skipif` checking model file existence).
- **External-service tests** (MCP) must handle the service being unavailable
  gracefully (skip, not fail).
- **Dashboard tests** start a real Node.js server process and fetch pages via
  HTTP. See `tests/test_dashboard.py` for the pattern.

### What to Assert

- Status codes, content presence, content absence, byte-identical comparisons
- Guardrail violations: status never "done" with fabricated evidence
- Episodic recall: exact match of logged content
- Semantic recall: correct fact in top-k results
- Backup/restore: byte-identical DB files before and after

---

## Git Conventions

- Commit messages start with the phase number: `"Phase N: short description"`
- Include a trailer: `Co-authored-by: Copilot App <223556219+Copilot@users.noreply.github.com>`
  (and/or your own credit line) on every commit that was assisted by AI.
- Do not commit `.astro/`, `dist/`, `node_modules/`, `.venv/`, `__pycache__/`,
  `.pytest_cache/`, `.playwright-mcp/`, `.env`, `.nvm/`, model files, or any
  `.db`/`.sqlite` files.
- Never amend a commit that has been pushed. Use a new commit instead.
- Never force-push.

---

## Known Blockers (Do Not Touch Unless Asked)

### Phase 4: Home Server GPU

The HP ProLiant DL360 Gen9's AMD GPU is absent from the PCI bus. This is
likely a physical hardware issue (seating/power/riser compatibility in a 1U
chassis). Do not attempt to fix this in software. The user is inspecting
physically.

**Do not attempt to work on Phase 4 or any network-RPC-related code unless the
user explicitly asks.**

### Home Server Security

The home server's SSH password is weak and should be rotated before further
network work. This is the user's responsibility. Do not mention the password
in any file that could be committed to the repository.

---

## Credits

This project was built with assistance from:
- **opencode** (https://opencode.ai) — AI coding assistant
- **sonnect** — architecture guidance and project design
- **Copilot App** — AI pair programming
