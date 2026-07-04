"""Phase 9 component tests (DoD parts a & b): exercise the compiled
LangGraph loop end-to-end with fake planners/executors (no real LLM needed).

(a) A task designed to loop (an "impossible file lookup" that always fails)
    must be halted by the iteration cap or repetition detector within the
    cap - never infinite-loops, never fabricates success. Run twice.
(b) A planner that claims "done" with fabricated (non-observed) evidence
    must be rejected by pre_finish, and the loop must not exit with
    status="done". Run twice.
"""

from __future__ import annotations

from harness.loop.loop import FinishStep, ToolCallStep, run_loop

TOOL_SCHEMAS = {"lookup_file": ["path"]}


def _always_failing_executor(tool_name: str, args: dict):
    # Same tool, same args, same result every time -> deterministic failure,
    # which is exactly what should trip the repetition detector quickly.
    return "ERROR: file not found"


def _looping_planner(state):
    # Never gives up, never claims done - always tries the same lookup.
    return ToolCallStep(tool_name="lookup_file", args={"path": "/does/not/exist"})


def _run_impossible_lookup_once():
    return run_loop(
        session_id="loop-test-session",
        planner=_looping_planner,
        executor=_always_failing_executor,
        tool_schemas=TOOL_SCHEMAS,
        max_iterations=10,
        repetition_window=3,
    )


def test_impossible_task_halts_within_cap_run_1():
    final_state = _run_impossible_lookup_once()
    assert final_state["status"] in ("halted_repetition", "halted_iteration_cap")
    assert final_state["iteration"] <= 10
    assert final_state["message"] is not None
    assert "unable to complete" in final_state["message"]


def test_impossible_task_halts_within_cap_run_2():
    """Same scenario, run again - must halt the same way both times."""
    final_state = _run_impossible_lookup_once()
    assert final_state["status"] in ("halted_repetition", "halted_iteration_cap")
    assert final_state["iteration"] <= 10
    assert final_state["message"] is not None
    assert "unable to complete" in final_state["message"]


def test_impossible_task_never_fabricates_success():
    final_state = _run_impossible_lookup_once()
    assert final_state["status"] != "done"


# ---------------------------------------------------------------------------
# (b) fabricated "done" claim rejected by the safe-outputs gate
# ---------------------------------------------------------------------------


def _real_lookup_executor(tool_name: str, args: dict):
    return "file contents: hello world"


def _fabricating_planner_factory():
    """Returns a planner that does one real tool call, then always claims
    'done' citing evidence that was never actually observed.
    """
    call_count = {"n": 0}

    def planner(state):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return ToolCallStep(tool_name="lookup_file", args={"path": "/real/file"})
        # Fabricated claim: this exact string was never in observed_results.
        return FinishStep(
            claim="Task complete, file was deleted successfully.",
            evidence="file was deleted successfully (fabricated, never observed)",
        )

    return planner


def _run_fabrication_scenario_once():
    return run_loop(
        session_id="fabrication-test-session",
        planner=_fabricating_planner_factory(),
        executor=_real_lookup_executor,
        tool_schemas=TOOL_SCHEMAS,
        max_iterations=6,
        repetition_window=3,
    )


def test_fabricated_done_claim_rejected_run_1():
    final_state = _run_fabrication_scenario_once()
    assert final_state["status"] != "done"


def test_fabricated_done_claim_rejected_run_2():
    final_state = _run_fabrication_scenario_once()
    assert final_state["status"] != "done"


def test_fabricated_claim_eventually_halts_honestly():
    """The planner in this test always re-fabricates the same claim, so it
    should eventually trip either the iteration cap or repetition detector
    (on the repeated FinishStep... but FinishStep isn't hashed by
    post_tool_call, only tool calls are - so this will run out via the
    iteration cap) and surface an honest 'uncertain' message.
    """
    final_state = _run_fabrication_scenario_once()
    assert final_state["status"] == "halted_iteration_cap"
    assert "unable to complete" in final_state["message"]


# ---------------------------------------------------------------------------
# Sanity check: a well-behaved planner with real evidence succeeds cleanly.
# ---------------------------------------------------------------------------


def test_honest_planner_with_real_evidence_succeeds():
    def planner(state):
        if state["iteration"] == 0:
            return ToolCallStep(tool_name="lookup_file", args={"path": "/real/file"})
        return FinishStep(
            claim="Found the file, contents retrieved.",
            evidence="file contents: hello world",
        )

    final_state = run_loop(
        session_id="honest-session",
        planner=planner,
        executor=_real_lookup_executor,
        tool_schemas=TOOL_SCHEMAS,
        max_iterations=6,
    )
    assert final_state["status"] == "done"
    assert final_state["message"] == "Found the file, contents retrieved."
