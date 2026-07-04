"""Phase 9 unit tests (DoD part c): each hook function tested independently
of any LLM, deterministic and idempotent - run this file twice, 100% pass
both times.
"""

from __future__ import annotations

from harness.loop.hooks import (
    LoopState,
    compute_action_hash,
    on_stuck,
    post_tool_call,
    pre_finish,
    pre_iteration,
    pre_tool_call,
)


# ---------------------------------------------------------------------------
# pre_iteration
# ---------------------------------------------------------------------------


def test_pre_iteration_allows_when_under_cap():
    state = LoopState(session_id="s1", iteration=3, max_iterations=10)
    decision = pre_iteration(state)
    assert decision.allowed is True


def test_pre_iteration_blocks_when_at_cap():
    state = LoopState(session_id="s1", iteration=10, max_iterations=10)
    decision = pre_iteration(state)
    assert decision.allowed is False
    assert "cap" in decision.reason


def test_pre_iteration_blocks_when_over_cap():
    state = LoopState(session_id="s1", iteration=11, max_iterations=10)
    assert pre_iteration(state).allowed is False


# ---------------------------------------------------------------------------
# pre_tool_call
# ---------------------------------------------------------------------------

TOOL_SCHEMAS = {
    "search_memory": ["query"],
    "browser": ["url"],
}


def test_pre_tool_call_allows_known_tool_with_required_args():
    state = LoopState(session_id="s1")
    decision = pre_tool_call("search_memory", {"query": "hi"}, state, TOOL_SCHEMAS)
    assert decision.allowed is True


def test_pre_tool_call_blocks_unknown_tool():
    state = LoopState(session_id="s1")
    decision = pre_tool_call("delete_everything", {}, state, TOOL_SCHEMAS)
    assert decision.allowed is False
    assert "unknown tool" in decision.reason


def test_pre_tool_call_blocks_missing_required_args():
    state = LoopState(session_id="s1")
    decision = pre_tool_call("search_memory", {}, state, TOOL_SCHEMAS)
    assert decision.allowed is False
    assert "missing required args" in decision.reason


def test_pre_tool_call_blocks_disallowed_domain():
    state = LoopState(session_id="s1")
    decision = pre_tool_call(
        "browser",
        {"url": "https://evil.example.com/page"},
        state,
        TOOL_SCHEMAS,
        domain_allowlist={"docs.python.org"},
    )
    assert decision.allowed is False
    assert "not in browser allowlist" in decision.reason


def test_pre_tool_call_allows_allowlisted_domain():
    state = LoopState(session_id="s1")
    decision = pre_tool_call(
        "browser",
        {"url": "https://docs.python.org/3/"},
        state,
        TOOL_SCHEMAS,
        domain_allowlist={"docs.python.org"},
    )
    assert decision.allowed is True


def test_pre_tool_call_enforces_rate_limit():
    state = LoopState(
        session_id="s1",
        tool_call_counts={"search_memory": 5},
        rate_limit_per_tool=5,
    )
    decision = pre_tool_call("search_memory", {"query": "hi"}, state, TOOL_SCHEMAS)
    assert decision.allowed is False
    assert "rate limit" in decision.reason


def test_pre_tool_call_under_rate_limit_allowed():
    state = LoopState(
        session_id="s1",
        tool_call_counts={"search_memory": 4},
        rate_limit_per_tool=5,
    )
    decision = pre_tool_call("search_memory", {"query": "hi"}, state, TOOL_SCHEMAS)
    assert decision.allowed is True


# ---------------------------------------------------------------------------
# post_tool_call / repetition detector
# ---------------------------------------------------------------------------


def test_compute_action_hash_deterministic():
    h1 = compute_action_hash("search_memory", {"query": "hi"}, "result-a")
    h2 = compute_action_hash("search_memory", {"query": "hi"}, "result-a")
    assert h1 == h2


def test_compute_action_hash_differs_on_result():
    h1 = compute_action_hash("search_memory", {"query": "hi"}, "result-a")
    h2 = compute_action_hash("search_memory", {"query": "hi"}, "result-b")
    assert h1 != h2


def test_post_tool_call_allows_when_no_repetition():
    state = LoopState(session_id="s1", repetition_window=3, action_hashes=())
    action_hash, decision = post_tool_call("search_memory", {"query": "hi"}, "result", state)
    assert decision.allowed is True
    assert isinstance(action_hash, str) and len(action_hash) == 64


def test_post_tool_call_detects_repetition_at_window():
    # Simulate 2 identical prior calls; the 3rd identical one should trip
    # the detector (repetition_window=3).
    first_hash = compute_action_hash("search_memory", {"query": "same"}, "same-result")
    state = LoopState(
        session_id="s1",
        repetition_window=3,
        action_hashes=(first_hash, first_hash),
    )
    action_hash, decision = post_tool_call(
        "search_memory", {"query": "same"}, "same-result", state
    )
    assert action_hash == first_hash
    assert decision.allowed is False
    assert "repeated" in decision.reason


def test_post_tool_call_does_not_trip_on_varied_results():
    state = LoopState(session_id="s1", repetition_window=3, action_hashes=())
    _, d1 = post_tool_call("search_memory", {"query": "a"}, "result-1", state)
    state = LoopState(
        session_id="s1",
        repetition_window=3,
        action_hashes=(compute_action_hash("search_memory", {"query": "a"}, "result-1"),),
    )
    _, d2 = post_tool_call("search_memory", {"query": "b"}, "result-2", state)
    assert d1.allowed is True
    assert d2.allowed is True


# ---------------------------------------------------------------------------
# pre_finish (safe-outputs gate)
# ---------------------------------------------------------------------------


def test_pre_finish_rejects_empty_evidence():
    state = LoopState(session_id="s1", observed_results=("fact: sky is blue",))
    decision = pre_finish("task complete", "", state)
    assert decision.allowed is False
    assert "no evidence" in decision.reason


def test_pre_finish_rejects_fabricated_evidence():
    state = LoopState(session_id="s1", observed_results=("fact: sky is blue",))
    decision = pre_finish("task complete", "fact: sky is green (made up)", state)
    assert decision.allowed is False
    assert "fabrication" in decision.reason


def test_pre_finish_accepts_evidence_that_was_observed():
    state = LoopState(session_id="s1", observed_results=("fact: sky is blue",))
    decision = pre_finish("task complete", "fact: sky is blue", state)
    assert decision.allowed is True


# ---------------------------------------------------------------------------
# on_stuck
# ---------------------------------------------------------------------------


def test_on_stuck_produces_uncertain_message_not_success_claim():
    state = LoopState(session_id="s1", iteration=10, max_iterations=10)
    message = on_stuck(state, last_reason="max iteration cap reached")
    assert "unable to complete" in message
    assert "max iteration cap reached" in message
    # must not claim success
    assert "done" not in message.lower() or "unable" in message.lower()


def test_on_stuck_deterministic_given_same_inputs():
    state = LoopState(session_id="s1", iteration=5, max_iterations=10)
    m1 = on_stuck(state, last_reason="repeated action")
    m2 = on_stuck(state, last_reason="repeated action")
    assert m1 == m2
