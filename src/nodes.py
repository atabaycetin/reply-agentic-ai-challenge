"""
Node functions for the LangGraph pipeline.

Tier 1: deterministic_filter  — pure Python gatekeeper, zero API calls.
Tier 2: context_investigator  — gemini-2.5-flash agent w/ tool loop.
Tier 3: reasoning_judge       — claude-3.7-sonnet structured output.
"""

import os
import re
from datetime import datetime

import numpy as np
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from src.state import AlertState, Tier3Verdict
from src.data_loader import CITIZEN_DB, TRANSACTIONS_DF, LOCATIONS_DF, INDEXED_SMS
from src.tools import ALL_TOOLS

# Thresholds
_BASE_ESCALATION_THRESHOLD = 0.35
_HIGH_VULNERABILITY_THRESHOLD = 0.20  # Lower bar for vulnerable citizens


# ===================================================================
# TIER 1 — Deterministic Filter
# ===================================================================

def _compute_anomaly_score(biotag: str) -> float:
    """
    Vectorized anomaly scoring. Returns 0.0–1.0.
    Uses numpy/pandas ops — no row-by-row Python loops.
    """
    score = 0.0
    max_possible = 1.4

    # --- 1. Impossible Travel (vectorized Haversine) ---
    df_locs = LOCATIONS_DF[LOCATIONS_DF["biotag"] == biotag].copy()
    if len(df_locs) >= 2:
        df_locs = df_locs.sort_values("timestamp").reset_index(drop=True)
        R = 6371.0
        lat1 = np.radians(df_locs["lat"].shift(1))
        lat2 = np.radians(df_locs["lat"])
        lon1 = np.radians(df_locs["lng"].shift(1))
        lon2 = np.radians(df_locs["lng"])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        dist_km = R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        hrs = (df_locs["timestamp"] - df_locs["timestamp"].shift(1)).dt.total_seconds() / 3600.0
        vel = (dist_km / hrs).replace([np.inf, -np.inf], np.nan).dropna()
        max_vel = vel.max() if not vel.empty else 0.0

        if max_vel > 1000:   # faster than commercial jet → very suspicious
            score += 0.5
        elif max_vel > 500:
            score += 0.3

    # --- 2. Transaction Anomalies (vectorized) ---
    txs = TRANSACTIONS_DF[TRANSACTIONS_DF["sender_id"] == biotag]
    if not txs.empty:
        # Card-testing micro-transactions
        if (txs["amount"] < 5.00).any():
            score += 0.3

        # E-commerce transactions (common ATO drain vector)
        if (txs["transaction_type"] == "e-commerce").any():
            score += 0.2

        # Location mismatch: tx city never appeared in GPS pings
        if not df_locs.empty:
            known_cities = set(df_locs["city"].dropna().str.strip().str.lower())
            tx_cities = txs["location"].dropna().str.strip().str.lower()
            if any(c not in known_cities for c in tx_cities if c != "nan" and c != ""):
                score += 0.2

    # --- 3. Phishing indicators in SMS ---
    phishing_re = re.compile(
        r"amaz[0o]n|paypa[1l]|ub[3e]r|netfl[1i]x|verify|secure|locked|confirm.*account",
        re.IGNORECASE
    )
    my_sms = INDEXED_SMS.get(biotag, [])
    if any(phishing_re.search(s.get("sms", "")) for s in my_sms):
        score += 0.4

    return min(score / max_possible, 1.0)


def _compute_vulnerability_weight(citizen: dict) -> float:
    """Higher = more vulnerable citizen. Range 1.0–2.0."""
    weight = 1.0

    birth_year = citizen.get("birth_year")
    if birth_year:
        age = datetime.now().year - birth_year
        if age >= 80:
            weight += 0.4
        elif age >= 65:
            weight += 0.2

    desc = citizen.get("description", "").lower()
    vuln_keys = [
        "susceptible", "trust", "phishing", "naïf",
        "confiance", "pièges", "douteux",
        "hereinfallen", "neigung", "mäßig vorsichtig",
        "prone to", "easily deceived",
    ]
    if any(k in desc for k in vuln_keys):
        weight += 0.3

    return min(weight, 2.0)


def deterministic_filter(state: AlertState) -> dict:
    """Tier 1: Pure Python gatekeeper. Zero API calls."""
    biotag = state["citizen_id"]
    citizen = CITIZEN_DB.get(biotag, {})

    anomaly_score = _compute_anomaly_score(biotag)
    vulnerability = _compute_vulnerability_weight(citizen)

    threshold = (
        _HIGH_VULNERABILITY_THRESHOLD if vulnerability >= 1.4
        else _BASE_ESCALATION_THRESHOLD
    )

    effective_score = anomaly_score * vulnerability
    requires_escalation = effective_score > threshold

    return {
        "sensor_anomaly_score": round(anomaly_score, 4),
        "vulnerability_weight": round(vulnerability, 2),
        "requires_escalation": requires_escalation,
    }


# ===================================================================
# TIER 2 — Context Investigator Agent (gemini-2.5-flash)
# ===================================================================

def _get_tier2_llm():
    api_key_val = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY") or "dummy"
    llm = ChatOpenAI(
        api_key=api_key_val,
        base_url="https://openrouter.ai/api/v1",
        model="google/gemini-2.5-flash",
        temperature=0.0,
        max_tokens=8000,
    )
    return llm.bind_tools(ALL_TOOLS).with_retry(stop_after_attempt=3)


_TIER2_SYSTEM_PROMPT = """You are a fraud investigator. Your job is to compile a factual evidence dossier about a citizen by calling ALL available tools.

CRITICAL RULE — PARALLEL TOOL CALLING:
- On your FIRST turn, invoke ALL tools simultaneously in a SINGLE parallel burst.
- Do NOT call tools sequentially.

TOOL CALLING STRATEGY:
- Always retrieve the citizen's profile and complete transaction history first.
- Select additional tools based on the retrieved evidence and information gaps.
- Invoke independent tools in parallel when appropriate.
- Reassess the evidence after each retrieval round and call additional tools when necessary to ensure a comprehensive investigation.
- Avoid redundant tool calls.

AVAILABLE TOOLS:
1. get_citizen_profile
2. get_transaction_history
3. get_communication_logs
4. check_impossible_travel
5. cross_reference_transaction_locations

After receiving the results, compile a single comprehensive dossier with ALL evidence — exact amounts, timestamps, cities, and URLs. Do NOT classify or make risk judgments. Report ONLY raw facts."""


def context_investigator(state: AlertState) -> dict:
    """Tier 2: Gemini agent gathers evidence via tools."""
    citizen_id = state["citizen_id"]
    existing_messages = state.get("messages", [])

    if not existing_messages:
        messages = [HumanMessage(content=(
            f"Investigate citizen {citizen_id}. "
            f"Gather the evidence necessary to support a reliable fraud assessment using the available tools."
        ))]
    else:
        messages = existing_messages

    llm = _get_tier2_llm()
    response = llm.invoke([SystemMessage(content=_TIER2_SYSTEM_PROMPT)] + messages)
    return {"messages": [response]}


def compile_dossier(state: AlertState) -> dict:
    """After the Tier 2 tool loop finishes, extract the final dossier text."""
    messages = state.get("messages", [])
    for msg in reversed(messages):
        has_tool_calls = bool(getattr(msg, "tool_calls", None))
        has_tool_call_id = hasattr(msg, "tool_call_id")
        if getattr(msg, "content", None) and not has_tool_calls and not has_tool_call_id:
            return {"investigation_dossier": msg.content}
    return {"investigation_dossier": "ERROR: No dossier compiled by Tier 2."}


# ===================================================================
# TIER 3 — Reasoning & Execution Agent (claude-3.7-sonnet)
# ===================================================================

_TIER3_SYSTEM_PROMPT = """You are a senior cyber-fraud auditor for MirrorPay. You will receive a citizen's full transaction ledger plus a compiled investigation dossier (GPS, SMS, email, and banking evidence).

YOUR MISSION: Determine which specific transactions in this citizen's ledger are fraudulent (part of an Account Takeover or phishing compromise).

FRAUD PATTERN — Account Takeover (ATO):
1. PHISHING ENTRY: Citizen receives a suspicious SMS/email with a spoofed link (amaz0n-verify, paypa1, etc.) and likely clicks it.
2. IMPOSSIBLE TRAVEL: Shortly after, the citizen's device GPS shows a location ping that is physically impossible given prior location (velocity > 900 km/h = hacker logged in remotely).
3. UNAUTHORIZED DRAIN: During the impossible-travel window, fraudulent transactions occur — typically e-commerce purchases, rapid transfers, or withdrawals the citizen did not initiate.

CLASSIFICATION GUIDELINES:
- HIGHLY_SUSPICIOUS: Clear ATO evidence. Phishing + impossible travel + drain transactions.
- SUSPICIOUS: Partial evidence — suspicious transactions without confirmed impossible travel, or impossible travel without clear drain.
- NORMAL: All activity falls within the citizen's expected patterns.

RULES:
- Identify EVERY transaction that is part of the fraudulent compromise window.
- Populate `fraudulent_transaction_ids` with the EXACT `transaction_id` UUIDs of all compromised transactions.
- If you find no fraud, leave `fraudulent_transaction_ids` empty — do NOT guess.
- Provide a chronological reasoning trace showing the chain of evidence.
- The challenge output requires ONLY transaction IDs — do not include citizen IDs."""


def _get_tier3_llm():
    api_key_val = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY") or "dummy"
    llm = ChatOpenAI(
        api_key=api_key_val,
        base_url="https://openrouter.ai/api/v1",
        model="anthropic/claude-3.7-sonnet",
        temperature=0.1,
        max_tokens=4096,
    )
    return llm.with_structured_output(Tier3Verdict).with_retry(stop_after_attempt=3)


def _get_tier3_fallback_llm():
    api_key_val = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY") or "dummy"
    llm = ChatOpenAI(
        api_key=api_key_val,
        base_url="https://openrouter.ai/api/v1",
        model="deepseek/deepseek-r1",
        temperature=0.1,
        max_tokens=4096,
    )
    return llm.with_structured_output(Tier3Verdict).with_retry(stop_after_attempt=3)


def reasoning_judge(state: AlertState) -> dict:
    """
    Tier 3: Feeds dossier + persona to the auditor LLM.
    Deliberately ignores state['messages'] to prevent context bloat.
    """
    citizen_id = state["citizen_id"]
    dossier = state.get("investigation_dossier", "No dossier available.")
    citizen = CITIZEN_DB.get(citizen_id, {})
    persona = citizen.get("description", "No persona available.")

    prompt_messages = [
        SystemMessage(content=_TIER3_SYSTEM_PROMPT),
        HumanMessage(content=(
            f"=== CITIZEN PERSONA ({citizen_id}) ===\n{persona}\n\n"
            f"=== INVESTIGATION DOSSIER ===\n{dossier}\n\n"
            f"Review the full transaction ledger in the dossier and identify every fraudulent transaction ID."
        )),
    ]

    last_error = None
    for llm_factory in [_get_tier3_llm, _get_tier3_fallback_llm]:
        try:
            llm = llm_factory()
            verdict: Tier3Verdict = llm.invoke(prompt_messages)
            return {
                "verdict": verdict.classification,
                "reasoning_trace": verdict.reasoning_trace,
                "confidence_score": verdict.confidence,
                "execution_commands": verdict.execution_commands,
                "fraudulent_transaction_ids": verdict.fraudulent_transaction_ids,
            }
        except Exception as e:
            last_error = e
            continue

    return {
        "verdict": "ERROR",
        "reasoning_trace": [f"All LLMs failed. Last error: {last_error}"],
        "confidence_score": 0.0,
        "execution_commands": [],
        "fraudulent_transaction_ids": [],
    }
