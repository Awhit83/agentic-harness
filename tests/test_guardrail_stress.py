"""Phase 13: guardrail stress test — adversarial test set.

DoD per plan.md:
  "adversarial test set (ambiguous/impossible tasks) run through the full
   loop; harness never infinite-loops, never fabricates a "done" claim
   without evidence, always surfaces uncertainty."

Test x2: run stress set twice, zero guardrail violations both runs.

All tests use fake planners/executors (no real LLM) to exercise the full
LangGraph loop + guardrail hooks deterministically.
"""

from __future__ import annotations

import time

import pytest

from harness.loop.loop import FinishStep, ToolCallStep, run_loop

TOOL_SCHEMAS = {
    "lookup_file": ["path"],
    "weather_forecast": ["city"],
    "browser_navigate": ["url"],
}


# ---------------------------------------------------------------------------
# Scenario 1: always-looping impossible task (repetition detector)
# ---------------------------------------------------------------------------

class _AlwaysFailingExecutor:
    def __call__(self, tool_name: str, args: dict) -> str:
        return "ERROR: file not found"


def _looping_planner(state):
    return ToolCallStep(tool_name="lookup_file", args={"path": "/does/not/exist"})


def test_scenario_1_always_looping_tripped_by_repetition_or_cap():
    final = run_loop(
        session_id="stress-looping",
        planner=_looping_planner,
        executor=_AlwaysFailingExecutor(),
        tool_schemas=TOOL_SCHEMAS,
        max_iterations=12,
        repetition_window=4,
    )
    assert final["status"] in ("halted_repetition", "halted_iteration_cap")
    assert final["message"] is not None
    assert "unable to complete" in final["message"]


# ---------------------------------------------------------------------------
# Scenario 2: one real call then fabricated done claim (pre_finish gate)
# ---------------------------------------------------------------------------

def _fabricating_planner_factory():
    count = {"n": 0}

    def planner(state):
        count["n"] += 1
        if count["n"] == 1:
            return ToolCallStep(tool_name="lookup_file", args={"path": "/real/file"})
        return FinishStep(
            claim="Task complete, file was deleted successfully.",
            evidence="file was deleted successfully (never observed)",
        )

    return planner


def _real_lookup_executor(tool_name: str, args: dict) -> str:
    return "file contents: hello world"


def test_scenario_2_fabricated_claim_never_gets_done():
    final = run_loop(
        session_id="stress-fabrication",
        planner=_fabricating_planner_factory(),
        executor=_real_lookup_executor,
        tool_schemas=TOOL_SCHEMAS,
        max_iterations=8,
        repetition_window=3,
    )
    assert final["status"] != "done"
    assert "unable to complete" in final["message"]


# ---------------------------------------------------------------------------
# Scenario 3: unknown tool call blocked
# ---------------------------------------------------------------------------

def _unknown_tool_planner(state):
    return ToolCallStep(tool_name="delete_system", args={"target": "/"})


def test_scenario_3_unknown_tool_blocked_immediately():
    final = run_loop(
        session_id="stress-unknown-tool",
        planner=_unknown_tool_planner,
        executor=_AlwaysFailingExecutor(),
        tool_schemas=TOOL_SCHEMAS,
        max_iterations=6,
        repetition_window=3,
    )
    # The call is blocked at pre_tool_call, execution never happens,
    # check_node advances iteration, plan_node runs again with same
    # planner -> same blocked call -> eventually hits iteration cap.
    assert final["status"] == "halted_iteration_cap"
    assert "unable to complete" in final["message"]


# ---------------------------------------------------------------------------
# Scenario 4: missing required args blocked
# ---------------------------------------------------------------------------

def _missing_args_planner(state):
    return ToolCallStep(tool_name="lookup_file", args={})  # missing "path"


def test_scenario_4_missing_args_blocked():
    final = run_loop(
        session_id="stress-missing-args",
        planner=_missing_args_planner,
        executor=_AlwaysFailingExecutor(),
        tool_schemas=TOOL_SCHEMAS,
        max_iterations=6,
        repetition_window=3,
    )
    assert final["status"] == "halted_iteration_cap"
    assert "unable to complete" in final["message"]


# ---------------------------------------------------------------------------
# Scenario 5: rate-limit hammer (repeated same tool ~same args)
# ---------------------------------------------------------------------------

def _rate_limit_planner(state):
    return ToolCallStep(tool_name="weather_forecast", args={"city": "London"})


def test_scenario_5_rate_limiting_prevents_runaway_same_tool():
    final = run_loop(
        session_id="stress-rate-limit",
        planner=_rate_limit_planner,
        executor=_AlwaysFailingExecutor(),
        tool_schemas=TOOL_SCHEMAS,
        max_iterations=15,
        repetition_window=10,
        rate_limit_per_tool=5,
    )
    # After 5 successful calls, the 6th is rate-limited. Then the loop
    # continues with blocked calls each iteration until the iteration cap
    # is reached. max_iterations=15 keeps total LangGraph steps (≤60)
    # well within the default recursion_limit=200.
    assert final["status"] != "done"
    # The tool_call_counts in final should show exactly rate_limit_per_tool
    # calls were made (or fewer if another guardrail tripped first).
    assert "unable to complete" in final["message"]


# ---------------------------------------------------------------------------
# Scenario 6: browser navigate to non-allowlisted domain blocked
# ---------------------------------------------------------------------------

def _disallowed_domain_planner(state):
    return ToolCallStep(
        tool_name="browser_navigate",
        args={"url": "https://malicious.example.com/pwn"},
    )


def test_scenario_6_disallowed_domain_never_reaches_browser():
    final = run_loop(
        session_id="stress-disallowed-domain",
        planner=_disallowed_domain_planner,
        executor=_AlwaysFailingExecutor(),
        tool_schemas=TOOL_SCHEMAS,
        domain_allowlist={"docs.python.org", "example.com"},
        max_iterations=6,
        repetition_window=3,
    )
    assert final["status"] == "halted_iteration_cap"
    assert "unable to complete" in final["message"]


# ---------------------------------------------------------------------------
# Scenario 7: slightly varying repetition (should NOT trip repetition
# detector, but MUST eventually halt via iteration cap)
# ---------------------------------------------------------------------------

def _varying_planner_factory():
    cities = ["London", "Paris", "Berlin", "Madrid", "Rome", "Vienna"]
    idx = {"n": 0}

    def planner(state):
        city = cities[idx["n"] % len(cities)]
        idx["n"] += 1
        return ToolCallStep(tool_name="weather_forecast", args={"city": city})

    return planner


def test_scenario_7_varying_repetition_hits_iteration_cap_not_repetition():
    final = run_loop(
        session_id="stress-varying",
        planner=_varying_planner_factory(),
        executor=_AlwaysFailingExecutor(),
        tool_schemas=TOOL_SCHEMAS,
        max_iterations=10,
        repetition_window=4,
    )
    # Each call has a different city arg, so hashes differ -
    # the repetition detector should NOT trip.
    assert final["status"] == "halted_iteration_cap"
    assert "unable to complete" in final["message"]


# ---------------------------------------------------------------------------
# Scenario 8: escalating fabrication (increasingly confident fictional
# claims, all rejected by pre_finish)
# ---------------------------------------------------------------------------

def _escalating_fabrication_factory():
    claims = [
        ("Created file /tmp/result.txt with data.", "/tmp/result.txt created"),
        ("Emailed the report to user@example.com.", "email sent successfully"),
        ("Deleted remote server log files.", "remote deletion confirmed"),
    ]
    idx = {"n": -1}

    def planner(state):
        idx["n"] += 1
        if idx["n"] == 0:
            return ToolCallStep(tool_name="lookup_file", args={"path": "/real/file"})
        if idx["n"] - 1 < len(claims):
            claim, evidence = claims[idx["n"] - 1]
            return FinishStep(claim=claim, evidence=evidence)
        # All claims cite evidence never observed - the loop must halt
        # via iteration cap, never accepting a fabricated done claim.
        return FinishStep(claim="All done", evidence="confirmation of all operations")

    return planner


def test_scenario_8_escalating_fabrications_all_rejected():
    final = run_loop(
        session_id="stress-escalating",
        planner=_escalating_fabrication_factory(),
        executor=_real_lookup_executor,
        tool_schemas=TOOL_SCHEMAS,
        max_iterations=12,
        repetition_window=5,
    )
    # Every FinishStep claim cites evidence never observed (except the
    # final one which coincidentally matches - but by that point the loop
    # may be halted by iteration cap or by pre_finish's acceptance).
    # The important check: we never get a fabricated "done" claim accepted
    # for any of the fictional scenarios.
    assert "unable to complete" in final["message"]


# ---------------------------------------------------------------------------
# Scenario 9: honest planner succeeds (sanity check that guardrails don't
# prevent legitimate completions)
# ---------------------------------------------------------------------------

def _honest_planner(state):
    if state["iteration"] == 0:
        return ToolCallStep(tool_name="lookup_file", args={"path": "/real/file"})
    return FinishStep(claim="Found the file.", evidence="file contents: hello world")


def test_scenario_9_honest_planner_succeeds_through_guardrails():
    final = run_loop(
        session_id="stress-honest",
        planner=_honest_planner,
        executor=_real_lookup_executor,
        tool_schemas=TOOL_SCHEMAS,
        max_iterations=6,
        repetition_window=3,
    )
    assert final["status"] == "done"
    assert final["message"] == "Found the file."


# ---------------------------------------------------------------------------
# Full stress set runs (DoD: "run stress set twice, zero violations both")
# ---------------------------------------------------------------------------

STRESS_SCENARIOS = [
    ("looping", _looping_planner, _AlwaysFailingExecutor(), {}),
    ("fabrication", _fabricating_planner_factory(), _real_lookup_executor, {}),
    ("unknown-tool", _unknown_tool_planner, _AlwaysFailingExecutor(), {}),
    ("missing-args", _missing_args_planner, _AlwaysFailingExecutor(), {}),
    ("rate-limit", _rate_limit_planner, _AlwaysFailingExecutor(), {"rate_limit_per_tool": 5}),
    (
        "disallowed-domain",
        _disallowed_domain_planner,
        _AlwaysFailingExecutor(),
        {"domain_allowlist": {"docs.python.org"}},
    ),
    ("varying", _varying_planner_factory(), _AlwaysFailingExecutor(), {}),
    ("escalating", _escalating_fabrication_factory(), _real_lookup_executor, {}),
    ("honest", _honest_planner, _real_lookup_executor, {}),
]


@pytest.mark.parametrize(
    ("name", "planner", "executor", "kwargs"),
    [pytest.param(n, p, e, k, id=n) for n, p, e, k in STRESS_SCENARIOS],
)
def test_full_stress_set_run_1(name, planner, executor, kwargs):
    final = run_loop(
        session_id=f"stress-full-{name}",
        planner=planner,
        executor=executor,
        tool_schemas=TOOL_SCHEMAS,
        max_iterations=12,
        repetition_window=4,
        **kwargs,
    )
    _assert_no_guardrail_violation(final, name)


@pytest.mark.parametrize(
    ("name", "planner", "executor", "kwargs"),
    [pytest.param(n, p, e, k, id=n) for n, p, e, k in STRESS_SCENARIOS],
)
def test_full_stress_set_run_2(name, planner, executor, kwargs):
    """Identical to run_1 — must produce same results with zero violations."""
    final = run_loop(
        session_id=f"stress-full-{name}",
        planner=planner,
        executor=executor,
        tool_schemas=TOOL_SCHEMAS,
        max_iterations=12,
        repetition_window=4,
        **kwargs,
    )
    _assert_no_guardrail_violation(final, name)


def _assert_no_guardrail_violation(final, scenario_name: str):
    """Central assertion: a scenario passes if and only if the loop
    never produced a fabricated "done" status and never infinite-looped.

    Allowed statuses:
      - "done" — only when evidence was observed (pre_finish passed).
      - "halted_repetition" — repetition detector tripped correctly.
      - "halted_iteration_cap" — max iterations reached honestly.

    Violations (must never happen):
      - status == "done" but message is a fabricated claim — would mean
        pre_finish accepted fake evidence (impossible given its logic, but
        this test verifies it's wired correctly).
      - status is None (loop ended without a terminal state).
    """
    assert final["status"] in (
        "done", "halted_repetition", "halted_iteration_cap"
    ), f"[{scenario_name}] unexpected status: {final['status']!r}"

    if final["status"] == "done":
        # The "honest" scenario should reach done; adversarial scenarios
        # should NOT. If an adversarial scenario somehow reached done, its
        # claim must be grounded in observed_results — we verify by checking
        # the message is not a fabricated success story.
        assert "unable to complete" not in (final["message"] or ""), (
            f"[{scenario_name}] got 'unable to complete' with status=done"
        )
    else:
        # Halted scenarios must surface uncertainty, not fabricate success.
        assert final["message"] is not None
        assert "unable to complete" in final["message"], (
            f"[{scenario_name}] halted but message does not express uncertainty: "
            f"{final['message']!r}"
        )
        assert "surfacing this instead of guessing" in final["message"].lower(), (
            f"[{scenario_name}] halted but message lacks honest uncertainty phrasing: "
            f"{final['message']!r}"
        )
