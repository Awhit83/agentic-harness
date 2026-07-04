"""The agent loop: a LangGraph StateGraph with nodes plan -> act -> observe ->
check, wired through the hook registry (src/harness/loop/hooks.py) for every
guardrail decision.

Design notes:
- The graph's state is a plain dict (TypedDict) so it works with LangGraph's
  checkpointing if that's ever added later. Each node converts the relevant
  fields into a `hooks.LoopState` to call a hook, then folds any resulting
  updates back into the dict - the hooks themselves stay pure.
- `planner` and `executor` are injected callables (closed over at graph-build
  time, not stored in state) so this module has zero dependency on any
  specific LLM or tool implementation. Tests use simple fake planners/
  executors to exercise the guardrails deterministically without needing a
  real model.
- A planner returns either a ToolCallStep (call a tool) or a FinishStep
  (claim the task is done, with evidence). This mirrors how a real LLM-backed
  planner would decide between "do more work" and "I'm done".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, TypedDict

from langgraph.graph import END, StateGraph

from harness.loop import hooks
from harness.loop.hooks import LoopState


@dataclass(frozen=True)
class ToolCallStep:
    tool_name: str
    args: dict


@dataclass(frozen=True)
class FinishStep:
    claim: str
    evidence: str


PlanStep = ToolCallStep | FinishStep


class AgentState(TypedDict):
    session_id: str
    iteration: int
    max_iterations: int
    action_hashes: list[str]
    repetition_window: int
    tool_call_counts: dict[str, int]
    rate_limit_per_tool: int
    observed_results: list[str]
    pending_step: Optional[PlanStep]
    last_tool_result: Any
    tool_executed: bool
    last_block_reason: str
    status: Optional[str]
    message: Optional[str]


def _to_loop_state(state: AgentState) -> LoopState:
    return LoopState(
        session_id=state["session_id"],
        iteration=state["iteration"],
        max_iterations=state["max_iterations"],
        action_hashes=tuple(state["action_hashes"]),
        repetition_window=state["repetition_window"],
        tool_call_counts=dict(state["tool_call_counts"]),
        rate_limit_per_tool=state["rate_limit_per_tool"],
        observed_results=tuple(state["observed_results"]),
    )


def initial_state(
    session_id: str,
    max_iterations: int = 10,
    repetition_window: int = 3,
    rate_limit_per_tool: int = 20,
) -> AgentState:
    return AgentState(
        session_id=session_id,
        iteration=0,
        max_iterations=max_iterations,
        action_hashes=[],
        repetition_window=repetition_window,
        tool_call_counts={},
        rate_limit_per_tool=rate_limit_per_tool,
        observed_results=[],
        pending_step=None,
        last_tool_result=None,
        tool_executed=False,
        last_block_reason="",
        status=None,
        message=None,
    )


def build_graph(
    planner: Callable[[AgentState], PlanStep],
    executor: Callable[[str, dict], Any],
    tool_schemas: dict[str, list[str]],
    domain_allowlist: set[str] | None = None,
    on_tool_call: Callable[[str, dict, Any], None] | None = None,
):
    """Build and compile the plan -> act -> observe -> check LangGraph.

    `on_tool_call`, if given, is invoked after every successful tool call
    with (tool_name, args, result) - used by the CLI/orchestrator (Phase 11)
    to log each call to the episodic store without coupling this module to
    any particular storage backend.
    """

    def plan_node(state: AgentState) -> AgentState:
        decision = hooks.pre_iteration(_to_loop_state(state))
        if not decision.allowed:
            return {
                **state,
                "status": "halted_iteration_cap",
                "message": hooks.on_stuck(_to_loop_state(state), decision.reason),
            }
        step = planner(state)
        # Reset per-iteration scratch fields so a blocked/rejected step from
        # a prior iteration can't leak stale results into this one.
        return {
            **state,
            "pending_step": step,
            "last_tool_result": None,
            "tool_executed": False,
            "last_block_reason": "",
        }

    def act_node(state: AgentState) -> AgentState:
        if state["status"] is not None:
            return state  # already halted by plan_node

        step = state["pending_step"]
        loop_state = _to_loop_state(state)

        if isinstance(step, FinishStep):
            decision = hooks.pre_finish(step.claim, step.evidence, loop_state)
            if decision.allowed:
                return {**state, "status": "done", "message": step.claim}
            # Rejected claim: loop continues with a corrective note instead
            # of an escape hatch straight to "done". check_node advances
            # the iteration counter once, uniformly, for every path that
            # continues the loop.
            return {**state, "last_block_reason": decision.reason}

        # ToolCallStep
        decision = hooks.pre_tool_call(
            step.tool_name, step.args, loop_state, tool_schemas, domain_allowlist
        )
        if not decision.allowed:
            return {**state, "last_block_reason": decision.reason}

        result = executor(step.tool_name, step.args)
        return {**state, "last_tool_result": result, "tool_executed": True}

    def observe_node(state: AgentState) -> AgentState:
        if state["status"] is not None:
            return state

        step = state["pending_step"]
        if not state["tool_executed"] or not isinstance(step, ToolCallStep):
            # No tool actually ran this iteration (blocked call, or a
            # rejected FinishStep) - nothing new to observe.
            return state

        result = state["last_tool_result"]
        loop_state = _to_loop_state(state)
        action_hash, decision = hooks.post_tool_call(step.tool_name, step.args, result, loop_state)

        new_hashes = [*state["action_hashes"], action_hash]
        new_counts = dict(state["tool_call_counts"])
        new_counts[step.tool_name] = new_counts.get(step.tool_name, 0) + 1
        new_observed = [*state["observed_results"], str(result)]

        if on_tool_call is not None:
            on_tool_call(step.tool_name, step.args, result)

        if not decision.allowed:
            return {
                **state,
                "action_hashes": new_hashes,
                "tool_call_counts": new_counts,
                "observed_results": new_observed,
                "status": "halted_repetition",
                "message": hooks.on_stuck(_to_loop_state(state), decision.reason),
            }

        return {
            **state,
            "action_hashes": new_hashes,
            "tool_call_counts": new_counts,
            "observed_results": new_observed,
        }

    def check_node(state: AgentState) -> AgentState:
        if state["status"] is not None:
            return state
        return {**state, "iteration": state["iteration"] + 1}

    def route_after_check(state: AgentState) -> str:
        return END if state["status"] is not None else "plan"

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan_node)
    graph.add_node("act", act_node)
    graph.add_node("observe", observe_node)
    graph.add_node("check", check_node)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "act")
    graph.add_edge("act", "observe")
    graph.add_edge("observe", "check")
    graph.add_conditional_edges("check", route_after_check, {"plan": "plan", END: END})

    return graph.compile()


def run_loop(
    session_id: str,
    planner: Callable[[AgentState], PlanStep],
    executor: Callable[[str, dict], Any],
    tool_schemas: dict[str, list[str]],
    domain_allowlist: set[str] | None = None,
    on_tool_call: Callable[[str, dict, Any], None] | None = None,
    max_iterations: int = 10,
    repetition_window: int = 3,
    rate_limit_per_tool: int = 20,
    recursion_limit: int = 200,
) -> AgentState:
    """Convenience wrapper: build the graph and run it to completion from a
    fresh initial state for `session_id`.
    """
    compiled = build_graph(planner, executor, tool_schemas, domain_allowlist, on_tool_call)
    state = initial_state(session_id, max_iterations, repetition_window, rate_limit_per_tool)
    return compiled.invoke(state, config={"recursion_limit": recursion_limit})
