"""
LangGraph graph definition for the fraud detection pipeline.

Compiles a StateGraph with:
  Tier 1  →  conditional edge  →  Tier 2 (agent + tool loop)  →  Tier 3  →  END
"""

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

from src.state import AlertState
from src.tools import ALL_TOOLS
from src.nodes import (
    deterministic_filter,
    context_investigator,
    compile_dossier,
    reasoning_judge,
)


def _should_escalate(state: AlertState) -> str:
    """Conditional edge after Tier 1: route to investigation or END."""
    if state.get("requires_escalation", False):
        return "investigate"
    return "end"


def _should_continue_tools(state: AlertState) -> str:
    """Conditional edge within Tier 2: continue tool loop or compile dossier."""
    messages = state.get("messages", [])
    if not messages:
        return "compile"

    last_message = messages[-1]

    # If the last message has tool_calls, route to the tool node
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"

    # Otherwise the agent is done — compile the dossier
    return "compile"


def build_graph() -> StateGraph:
    """Build and compile the full 3-tier LangGraph pipeline."""

    workflow = StateGraph(AlertState)

    # --- Add nodes ---
    workflow.add_node("tier1_filter", deterministic_filter)
    workflow.add_node("tier2_investigator", context_investigator)
    workflow.add_node("tier2_tools", ToolNode(ALL_TOOLS))
    workflow.add_node("tier2_compile", compile_dossier)
    workflow.add_node("tier3_judge", reasoning_judge)

    # --- Set entry point ---
    workflow.set_entry_point("tier1_filter")

    # --- Tier 1 → conditional routing ---
    workflow.add_conditional_edges(
        "tier1_filter",
        _should_escalate,
        {
            "investigate": "tier2_investigator",
            "end": END,
        },
    )

    # --- Tier 2: agent ↔ tool loop ---
    workflow.add_conditional_edges(
        "tier2_investigator",
        _should_continue_tools,
        {
            "tools": "tier2_tools",
            "compile": "tier2_compile",
        },
    )

    # After tools execute, go back to the investigator to continue
    workflow.add_edge("tier2_tools", "tier2_investigator")

    # After dossier is compiled, move to Tier 3
    workflow.add_edge("tier2_compile", "tier3_judge")

    # --- Tier 3 → END ---
    workflow.add_edge("tier3_judge", END)

    return workflow.compile()
