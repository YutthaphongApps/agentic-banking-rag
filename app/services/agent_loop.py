"""
app/services/agent_loop.py - Hand-written ReAct tool-calling loop.

This is the "act" half of agentic recovery: the LLM reasons, asks for a banking
tool, we execute it, feed the result back, and let it reason again — until it
produces a final grounded answer or we hit the iteration cap.

It is deliberately written by hand (no framework) so the boilerplate is VISIBLE —
each block tagged "BOILERPLATE" below is something a framework would subsume.

────────────────────────────────────────────────────────────────────────────────
PRODUCTION NOTE — when this manual loop should become LangGraph:
  This is one node (RECOMMEND_SOP), 4 tools, a linear ReAct loop (~90 lines). At
  this size the hand-rolled loop is the right call: transparent, auditable, zero
  extra dependency. Reach for LangGraph (StateGraph / create_react_agent) when:
    • the conversation grows MULTIPLE agent nodes / branching sub-flows,
    • you need human-in-the-loop checkpoints or to persist agent state across turns,
    • you want parallel tool calls, automatic retries, or streaming,
    • message-history bookkeeping (the BOILERPLATE blocks) stops being incidental.
  What LangGraph would replace here:
    - BOILERPLATE 1/2 (append assistant tool_calls + tool results, thread by
      tool_call_id)        → StateGraph message state / ToolNode
    - json.loads(arguments) + validation → ToolNode + Pydantic tool args
    - the max_iterations guard + "what to do at the cap" → recursion_limit + edges
    - the imperative `if recommended_action == ESCALATE` routing → conditional edges
────────────────────────────────────────────────────────────────────────────────

⚠️ SECURITY (IDOR): the model fills a `customer_id` argument, but we OVERWRITE it
with the server-authenticated id for the session before dispatch — so the model can
never pivot to another customer's data. This is enforced here, in the loop.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Callable

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.services.banking_tools import (
    CUSTOMER_ID_TOOLS,
    TOOL_DEFINITIONS,
    dispatch_tool,
    mask_arguments,
)

logger = logging.getLogger(__name__)

ESCALATE_ACTION = "ESCALATE"


@dataclass
class ToolInvocation:
    """One executed tool call within a turn — masked, safe to persist in audit."""

    name: str
    args: dict          # masked (customer_id is an anonymized token)
    result: dict        # masked by construction (banking_tools)
    iteration: int


@dataclass
class AgentResult:
    """Outcome of the whole tool loop for one turn."""

    answer: str
    tool_invocations: list[ToolInvocation] = field(default_factory=list)
    forced_escalation: bool = False
    escalation_reason: str | None = None
    iterations: int = 0
    hit_iteration_cap: bool = False


def _assistant_message(msg, tool_calls) -> dict:
    """BOILERPLATE: rebuild the assistant turn (text + tool_calls) so the next LLM
    call sees its own request in history. A framework keeps this state for you."""
    return {
        "role": "assistant",
        "content": msg.content or "",
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments
                    if isinstance(tc.function.arguments, str)
                    else json.dumps(tc.function.arguments, ensure_ascii=False),
                },
            }
            for tc in tool_calls
        ],
    }


def run_tool_loop(
    llm,
    *,
    system_prompt: str,
    user_content: str,
    customer_id: str,
    tools: list[dict] | None = None,
    dispatch: Callable[[str, dict], dict] = dispatch_tool,
    max_iterations: int = 3,
) -> AgentResult:
    """Drive a ReAct tool-calling loop.

    Args:
        llm: anything exposing ``chat_with_tools(messages, tools)`` → an OpenAI-shaped
            response (``.choices[0].message`` with ``.content`` / ``.tool_calls``).
            This is the single stub point in tests (no tokens spent).
        system_prompt / user_content: the grounded prompt (SOP context lives here).
        customer_id: the server-authenticated id; OVERWRITES any model-supplied id.
        dispatch: tool dispatcher (injectable for tests).
        max_iterations: hard cap on LLM↔tool rounds (cost/latency + anti-loop guard).
    """
    tools = tools if tools is not None else TOOL_DEFINITIONS
    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    invocations: list[ToolInvocation] = []
    forced_escalation = False
    escalation_reason: str | None = None

    for iteration in range(1, max_iterations + 1):
        resp = llm.chat_with_tools(messages, tools)
        msg = resp.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None)

        # ReAct natural stop: the model answered instead of asking for a tool.
        if not tool_calls:
            return AgentResult(
                answer=msg.content or "",
                tool_invocations=invocations,
                forced_escalation=forced_escalation,
                escalation_reason=escalation_reason,
                iterations=iteration,
            )

        # BOILERPLATE 1: echo the assistant's tool request back into history.
        messages.append(_assistant_message(msg, tool_calls))

        # BOILERPLATE 2: run each tool, thread each result back by tool_call_id.
        for tc in tool_calls:
            name = tc.function.name
            try:
                raw = tc.function.arguments
                args = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
            except (json.JSONDecodeError, TypeError):
                args = {}

            # SECURITY (IDOR): never trust the model's customer_id — pin it to the
            # session's authenticated id for every customer-scoped tool.
            if name in CUSTOMER_ID_TOOLS:
                args["customer_id"] = customer_id

            result = dispatch(name, args)
            invocations.append(
                ToolInvocation(name=name, args=mask_arguments(args), result=result, iteration=iteration)
            )

            # A tool can drive escalation (e.g. high-risk device / fraud signal).
            if result.get("recommended_action") == ESCALATE_ACTION:
                forced_escalation = True
                escalation_reason = f"tool_signal:{name}"

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": name,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    # Cap reached: the model kept asking for tools and never produced an answer.
    # PRODUCTION NOTE (banking): when the agent can't converge, the SAFE action is a
    # human handoff — never a guessed answer. Force escalation.
    logger.warning("agent loop hit max_iterations=%d without a final answer -> escalate", max_iterations)
    return AgentResult(
        answer="",
        tool_invocations=invocations,
        forced_escalation=True,
        escalation_reason="tool_loop_exhausted",
        iterations=max_iterations,
        hit_iteration_cap=True,
    )


def _run_self_test() -> int:
    """Loop-logic tests with a SCRIPTED stub LLM (no Azure, no tokens)."""
    from types import SimpleNamespace

    passed = 0
    failed = 0

    def check(name: str, condition: bool, detail: str = "") -> None:
        nonlocal passed, failed
        passed += condition
        failed += not condition
        status = "PASS" if condition else "FAIL"
        print(f"[{status}] {name}" + (f" :: {detail}" if detail else ""))

    # ── Fake OpenAI-shaped objects ──
    def fake_tool_call(call_id: str, name: str, args: dict):
        return SimpleNamespace(
            id=call_id, type="function",
            function=SimpleNamespace(name=name, arguments=json.dumps(args)),
        )

    def fake_resp(content=None, tool_calls=None):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))]
        )

    class StubLLM:
        """Pops one scripted response per chat_with_tools call; records messages seen."""

        def __init__(self, scripted):
            self.scripted = list(scripted)
            self.seen: list[list[dict]] = []

        def chat_with_tools(self, messages, tools):
            self.seen.append([dict(m) for m in messages])
            return self.scripted.pop(0)

    print("=" * 64)
    print("AGENT LOOP — ReAct tool loop (stub LLM)")
    print("=" * 64)

    # ── (a) No tool call → final answer in one iteration ──
    print("\n--- a: no tool → immediate answer ---")
    llm = StubLLM([fake_resp(content="คำตอบ [Source: recovery_otp_sop.txt]")])
    res = run_tool_loop(llm, system_prompt="S", user_content="U", customer_id="cust_1")
    check("a answer returned", res.answer.startswith("คำตอบ"), res.answer)
    check("a 1 iteration", res.iterations == 1, str(res.iterations))
    check("a no invocations", res.tool_invocations == [])
    check("a not escalated", not res.forced_escalation)

    # ── (b) One tool call, then a final answer (2 iterations) ──
    print("\n--- b: one tool then answer ---")
    llm = StubLLM([
        fake_resp(tool_calls=[fake_tool_call("call_1", "check_otp_delivery_status", {"customer_id": "x"})]),
        fake_resp(content="ตามขั้นตอน [Source: recovery_otp_sop.txt]"),
    ])
    res = run_tool_loop(llm, system_prompt="S", user_content="U", customer_id="cust_b")
    check("b 2 iterations", res.iterations == 2, str(res.iterations))
    check("b 1 invocation recorded", len(res.tool_invocations) == 1)
    check("b invocation has masked result (no error)", "error" not in res.tool_invocations[0].result)
    # tool_call_id threading: the 2nd LLM call must have seen assistant(tool_calls) + tool(result)
    second_call_msgs = llm.seen[1]
    roles = [m["role"] for m in second_call_msgs]
    check("b history has assistant+tool appended", roles[-2:] == ["assistant", "tool"], str(roles))
    tool_msg = second_call_msgs[-1]
    check("b tool msg threaded by tool_call_id", tool_msg.get("tool_call_id") == "call_1", str(tool_msg))

    # ── (A) IDOR: model supplies a DIFFERENT customer_id → server override wins ──
    print("\n--- A: IDOR override (security) ---")
    seen_ids: list[str] = []

    def recording_dispatch(name, args):
        seen_ids.append(args.get("customer_id"))
        return {"recommended_action": "PROCEED"}

    llm = StubLLM([
        # Attacker-style: the model tries to look up customer "victim_999".
        fake_resp(tool_calls=[fake_tool_call("c1", "get_customer_profile", {"customer_id": "victim_999"})]),
        fake_resp(content="done"),
    ])
    res = run_tool_loop(llm, system_prompt="S", user_content="U",
                        customer_id="session_owner_001", dispatch=recording_dispatch)
    check("A tool was called with the SESSION id, not the model's id",
          seen_ids == ["session_owner_001"], str(seen_ids))
    check("A model-supplied id never reached dispatch", "victim_999" not in seen_ids)
    check("A audit args show overridden id",
          res.tool_invocations[0].args.get("customer_id") == "session_owner_001")

    # ── tool-driven escalation: result recommends ESCALATE ──
    print("\n--- escalation from tool signal ---")
    llm = StubLLM([
        fake_resp(tool_calls=[fake_tool_call("c1", "check_device_registration_status", {"customer_id": "x"})]),
        fake_resp(content="should still escalate"),
    ])
    res = run_tool_loop(llm, system_prompt="S", user_content="U", customer_id="cust_e",
                        dispatch=lambda n, a: {"device_risk": "high", "recommended_action": "ESCALATE"})
    check("esc forced_escalation set", res.forced_escalation)
    check("esc reason names the tool",
          res.escalation_reason == "tool_signal:check_device_registration_status", str(res.escalation_reason))

    # ── (C) Cap reached: model never stops asking for tools → escalate, don't guess ──
    print("\n--- C: max_iterations exhausted → escalate ---")
    always_tool = [
        fake_resp(tool_calls=[fake_tool_call(f"c{i}", "get_customer_profile", {"customer_id": "x"})])
        for i in range(5)
    ]
    llm = StubLLM(always_tool)
    res = run_tool_loop(llm, system_prompt="S", user_content="U", customer_id="cust_c", max_iterations=3)
    check("C hit_iteration_cap", res.hit_iteration_cap)
    check("C forced_escalation (safe handoff, not a guess)", res.forced_escalation)
    check("C reason == tool_loop_exhausted", res.escalation_reason == "tool_loop_exhausted")
    check("C empty answer (no fabrication)", res.answer == "")
    check("C iterations == cap", res.iterations == 3, str(res.iterations))

    # ── bad JSON args → dispatch still called with {} (no crash) ──
    print("\n--- robustness: malformed tool arguments ---")
    bad = SimpleNamespace(
        id="cb", type="function",
        function=SimpleNamespace(name="get_customer_profile", arguments="{not json"),
    )
    llm = StubLLM([fake_resp(tool_calls=[bad]), fake_resp(content="ok")])
    res = run_tool_loop(llm, system_prompt="S", user_content="U", customer_id="cust_j")
    check("bad-json turn still completes", res.answer == "ok")
    check("bad-json still pinned session id", res.tool_invocations[0].args.get("customer_id") == "cust_j")

    print("\n" + "-" * 64)
    total = passed + failed
    print(f"SUMMARY: {passed}/{total} passed, {failed} failed")
    print("-" * 64)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    import sys

    sys.exit(_run_self_test())
