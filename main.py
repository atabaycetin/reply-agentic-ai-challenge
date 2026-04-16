"""
Main entry point for the Multi-Agent Fraud Detection pipeline.

Iterates over all citizens in the active dataset (parallelized via ThreadPoolExecutor),
invokes the LangGraph pipeline with a fresh state per citizen, collects the
fraudulent transaction IDs output by Tier 3, and writes the final submission.txt.

USAGE:
  python main.py                          # process all citizens in default dataset
  python main.py --ids XXXX YYYY          # process specific citizen biotags
  python main.py --workers 5              # control parallelism
  DATA_DIR=data/deus_ex_train python main.py   # switch dataset via env var
"""

import os
import csv
import logging
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import ulid
from dotenv import load_dotenv
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler

from src.state import AlertState
from src.data_loader import ALL_BIOTAGS, CITIZEN_DB
from src.graph import build_graph

load_dotenv()

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("pipeline.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

CSV_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Langfuse
# ---------------------------------------------------------------------------
def _init_langfuse():
    team = os.getenv("TEAM_NAME", "Malto-1").replace(" ", "-")
    session_id = f"{team}-{ulid.new().str}"
    client = Langfuse(
        public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
        secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
        host=os.getenv("LANGFUSE_HOST", "https://challenges.reply.com/langfuse"),
    )
    return client, session_id


# ---------------------------------------------------------------------------
# State builder
# ---------------------------------------------------------------------------
def _build_initial_state(citizen_id: str) -> AlertState:
    """Build a fresh, citizen-centric state for the pipeline."""
    return {
        "messages": [],
        "citizen_id": citizen_id,
        "sensor_anomaly_score": 0.0,
        "vulnerability_weight": 1.0,
        "requires_escalation": False,
        "investigation_dossier": "",
        "verdict": None,
        "reasoning_trace": [],
        "confidence_score": None,
        "execution_commands": [],
        "fraudulent_transaction_ids": [],
    }


# ---------------------------------------------------------------------------
# Per-citizen worker
# ---------------------------------------------------------------------------
def process_citizen(citizen_id: str, session_id: str, graph, csv_file: str, fieldnames: list):
    """Runs one citizen through the full 3-tier pipeline."""
    logger.info(f"START: {citizen_id}")

    state = _build_initial_state(citizen_id)

    langfuse_handler = CallbackHandler()
    try:
        final_state = graph.invoke(
            state,
            config={
                "callbacks": [langfuse_handler],
                "recursion_limit": 25,
                "metadata": {
                    "langfuse_session_id": session_id,
                    "citizen_id": citizen_id,
                },
            },
        )
    except Exception as e:
        logger.error(f"FAIL: {citizen_id}: {e}")
        final_state = {**state, "verdict": "ERROR", "reasoning_trace": [str(e)]}

    verdict = final_state.get("verdict") or "NORMAL"
    escalated = final_state.get("requires_escalation", False)
    anomaly_score = final_state.get("sensor_anomaly_score", 0.0)
    vulnerability = final_state.get("vulnerability_weight", 1.0)
    confidence = final_state.get("confidence_score")
    reasoning = final_state.get("reasoning_trace") or []
    fraud_tx_ids = final_state.get("fraudulent_transaction_ids") or []

    # Ensure fraud_tx_ids is always a clean list of strings
    if isinstance(fraud_tx_ids, str):
        fraud_tx_ids = [fraud_tx_ids] if fraud_tx_ids else []

    citizen = CITIZEN_DB.get(citizen_id, {})
    res = {
        "CitizenID": citizen_id,
        "Name": f"{citizen.get('first_name', '?')} {citizen.get('last_name', '?')}",
        "Verdict": verdict,
        "AnomalyScore": anomaly_score,
        "VulnerabilityWeight": vulnerability,
        "Escalated": escalated,
        "Confidence": confidence,
        "ReasoningTrace": " | ".join(reasoning) if reasoning else "",
        "FraudulentTXs": ";".join(fraud_tx_ids),  # CSV-safe string
    }

    with CSV_LOCK:
        with open(csv_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow(res)

    logger.info(f"DONE: {citizen_id} -> {verdict} | fraud_txs={len(fraud_tx_ids)}")
    return {"CitizenID": citizen_id, "FraudulentTXs": fraud_tx_ids}


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Multi-Agent Fraud Detection Pipeline")
    parser.add_argument("--ids", nargs="+", help="Specific citizen biotags to process")
    parser.add_argument("--workers", type=int, default=5, help="Parallel workers")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Multi-Agent Fraud Detection Pipeline INITIALIZED")
    logger.info(f"Dataset: {os.getenv('DATA_DIR', 'data/the_truman_show_train')}")
    logger.info("=" * 60)

    langfuse_client, session_id = _init_langfuse()
    logger.info(f"Langfuse Session: {session_id}")

    graph = build_graph()

    target_ids = args.ids if args.ids else ALL_BIOTAGS
    logger.info(f"Citizens to process: {len(target_ids)}")

    # Output CSV (incremental)
    results_file = "truman_results.csv"
    fieldnames = [
        "CitizenID", "Name", "Verdict", "AnomalyScore",
        "VulnerabilityWeight", "Escalated", "Confidence",
        "ReasoningTrace", "FraudulentTXs",
    ]
    with open(results_file, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    all_fraud_tx_ids: list[str] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(process_citizen, cid, session_id, graph, results_file, fieldnames): cid
            for cid in target_ids
        }
        for future in as_completed(futures):
            cid = futures[future]
            try:
                res = future.result()
                all_fraud_tx_ids.extend(res.get("FraudulentTXs", []))
            except Exception as exc:
                logger.error(f"UNCAUGHT exception for {cid}: {exc}")

    # ---------------------------------------------------------------------------
    # Write submission.txt — strict ASCII, one transaction_id per line, no extras
    # ---------------------------------------------------------------------------
    # Deduplicate, strip whitespace, remove blanks
    clean_ids = sorted({str(tid).strip() for tid in all_fraud_tx_ids if str(tid).strip()})

    submission_file = "submission.txt"
    with open(submission_file, "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(clean_ids))

    logger.info(f"Saved: {submission_file} — {len(clean_ids)} fraudulent transaction IDs")

    # Write session ID for Langfuse lookup
    with open("langfuse_session_id.txt", "w", encoding="utf-8") as f:
        f.write(session_id)

    langfuse_client.flush()
    logger.info(f"Langfuse traces flushed. Session: {session_id}")
    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE")


if __name__ == "__main__":
    main()
