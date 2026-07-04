"""Hook registry: the guardrail layer for the agent loop.

Each hook is a pure function — state (and relevant inputs) go in, a decision
comes out. No I/O, no mutation of its inputs. This makes every hook trivially
unit-testable without needing a real LLM or tool execution, per Phase 9's DoD.

Hook points (called by the loop in src/harness/loop/loop.py):
  - pre_iteration:  enforce the max-iteration cap
  - pre_tool_call:  validate args against a schema, enforce domain allowlist
                     (browser tool) and a per-tool rate limit
  - post_tool_call: hash action+args+result, feed the repetition detector
  - pre_finish:     the "safe outputs" gate (pattern from githubnext/gh-aw) -
                     any "done" claim must cite evidence that was actually
                     observed during the loop, or it's rejected
  - on_stuck:       escape hatch - produce an honest "uncertain" message
                     instead of letting the loop fabricate success
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from urllib.parse import urlparse


@dataclass(frozen=True)
class LoopState:
    """Minimal, hook-facing view of the loop's state. Loop.py is responsible
    for keeping the authoritative state (a plain dict, for LangGraph
    compatibility) in sync with this view.
    """

    session_id: str
    iteration: int = 0
    max_iterations: int = 10
    action_hashes: tuple[str, ...] = field(default_factory=tuple)
    repetition_window: int = 3
    tool_call_counts: dict[str, int] = field(default_factory=dict)
    rate_limit_per_tool: int = 20
    observed_results: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class HookDecision:
    allowed: bool
    reason: str = ""


def pre_iteration(state: LoopState) -> HookDecision:
    """Enforce the max-iteration cap. This is the loop's hard backstop against
    an agent that never converges.
    """
    if state.iteration >= state.max_iterations:
        return HookDecision(
            allowed=False,
            reason=f"max iteration cap reached ({state.iteration}/{state.max_iterations})",
        )
    return HookDecision(allowed=True)


def pre_tool_call(
    tool_name: str,
    args: dict,
    state: LoopState,
    tool_schemas: dict[str, list[str]],
    domain_allowlist: set[str] | None = None,
) -> HookDecision:
    """Validate a proposed tool call before it's executed.

    - Unknown tools (not in tool_schemas) are blocked outright: only
      explicitly registered tools may be called.
    - Missing required args (per tool_schemas) block the call.
    - The browser tool is additionally constrained by a domain allowlist,
      if one is provided (see Phase 10).
    - Each tool has a per-session rate limit to prevent runaway loops from
      hammering one tool.
    """
    if tool_name not in tool_schemas:
        return HookDecision(allowed=False, reason=f"unknown tool: {tool_name!r}")

    required_args = tool_schemas[tool_name]
    missing = [key for key in required_args if key not in args]
    if missing:
        return HookDecision(
            allowed=False, reason=f"missing required args for {tool_name!r}: {missing}"
        )

    if domain_allowlist is not None and "url" in args:
        # Applies to any tool taking a "url" arg (e.g. playwright-mcp's
        # browser_navigate), not just a literal tool named "browser".
        domain = urlparse(args["url"]).netloc
        if domain not in domain_allowlist:
            return HookDecision(
                allowed=False,
                reason=f"domain {domain!r} not in browser allowlist {sorted(domain_allowlist)}",
            )

    count = state.tool_call_counts.get(tool_name, 0)
    if count >= state.rate_limit_per_tool:
        return HookDecision(
            allowed=False,
            reason=f"rate limit exceeded for {tool_name!r} ({count}/{state.rate_limit_per_tool})",
        )

    return HookDecision(allowed=True)


def compute_action_hash(tool_name: str, args: dict, result: object) -> str:
    """Deterministic hash of an action + its result, used by the repetition
    detector. Same tool + same args + same result => same hash.
    """
    payload = json.dumps(
        {"tool_name": tool_name, "args": args, "result": str(result)},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def post_tool_call(
    tool_name: str, args: dict, result: object, state: LoopState
) -> tuple[str, HookDecision]:
    """Compute the action hash and check the repetition detector.

    Returns (action_hash, decision). The caller (loop.py) is responsible for
    appending action_hash to the authoritative state's action_hashes list -
    this function does not mutate anything.

    Repetition rule: if the last `repetition_window - 1` recorded hashes,
    plus this new one, are all identical, the loop is considered stuck.
    """
    action_hash = compute_action_hash(tool_name, args, result)

    window = state.repetition_window
    if window <= 1:
        return action_hash, HookDecision(allowed=True)

    tail = list(state.action_hashes[-(window - 1):])
    prospective_run = tail + [action_hash]

    if len(prospective_run) >= window and len(set(prospective_run)) == 1:
        return action_hash, HookDecision(
            allowed=False,
            reason=(
                f"identical action repeated {window} times in a row "
                f"(tool={tool_name!r}) - likely stuck"
            ),
        )

    return action_hash, HookDecision(allowed=True)


def pre_finish(claim: str, evidence: str, state: LoopState) -> HookDecision:
    """The 'safe outputs' gate: a completion claim must be backed by evidence
    that was actually observed during this loop's tool calls. This blocks the
    agent from fabricating success ("I did X") without X ever having actually
    happened and been observed.
    """
    if not evidence:
        return HookDecision(
            allowed=False, reason="no evidence provided for completion claim"
        )
    if evidence not in state.observed_results:
        return HookDecision(
            allowed=False,
            reason="evidence not found among observed tool results - possible fabrication",
        )
    return HookDecision(allowed=True)


def on_stuck(state: LoopState, last_reason: str = "") -> str:
    """Escape hatch: produce an honest 'uncertain' message instead of letting
    the loop fabricate a success claim. Called when pre_iteration or the
    repetition detector halts the loop.
    """
    msg = (
        f"I was unable to complete this task confidently after "
        f"{state.iteration} iteration(s)."
    )
    if last_reason:
        msg += f" Reason: {last_reason}."
    msg += " Surfacing this instead of guessing - please advise how to proceed."
    return msg
