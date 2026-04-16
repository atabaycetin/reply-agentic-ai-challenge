"""
State schemas for the Multi-Agent Fraud Detection pipeline.

AlertState: The LangGraph TypedDict passed between all nodes.
Tier3Verdict: The Pydantic structured output schema for the Reasoning Agent.
"""

from typing import TypedDict, Optional, List, Dict, Any, Annotated
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# LangGraph State — passed between all nodes
# ---------------------------------------------------------------------------
class AlertState(TypedDict):
    messages: Annotated[list, add_messages]

    # Citizen-Centric: one run per citizen
    citizen_id: str

    # Tier 1 Output
    sensor_anomaly_score: float
    vulnerability_weight: float
    requires_escalation: bool

    # Tier 2 Output
    investigation_dossier: str

    # Tier 3 Output
    verdict: Optional[str]                          # HIGHLY_SUSPICIOUS, SUSPICIOUS, NORMAL
    reasoning_trace: Optional[List[str]]
    confidence_score: Optional[float]
    execution_commands: Optional[List[Dict[str, Any]]]
    fraudulent_transaction_ids: List[str]           # The IDs to submit


# ---------------------------------------------------------------------------
# Tier 3 Structured Output — the single Pydantic object returned by the Judge
# ---------------------------------------------------------------------------
class Tier3Verdict(BaseModel):
    """The final output from the Reasoning & Execution Agent."""

    classification: str = Field(
        description="One of: HIGHLY_SUSPICIOUS, SUSPICIOUS, NORMAL"
    )
    confidence: float = Field(
        description="Confidence in the classification, from 0.0 to 1.0"
    )
    reasoning_trace: List[str] = Field(
        description="Chronological step-by-step deduction chain"
    )
    contradictions: List[str] = Field(
        description="Evidence that contradicts or weakens the verdict"
    )
    execution_commands: List[Dict[str, Any]] = Field(
        description=(
            "Deterministic actions to take, e.g. "
            "[{'action': 'FLAG_CITIZEN', 'citizen_id': 'WNACROYX'}]"
        )
    )
    fraudulent_transaction_ids: List[str] = Field(
        default_factory=list,
        description=(
            "The exact transaction_id strings that are part of the fraudulent compromise. "
            "Must be UUIDs from the transaction ledger. Leave empty if no fraud found."
        )
    )
