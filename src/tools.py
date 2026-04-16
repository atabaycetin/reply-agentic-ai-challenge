"""
@tool functions for Tier 2 — the Context Investigator Agent.

CRUCIAL RULE (Tool Boundary):
  These tools are "Detectives." They perform heavy mathematical and
  statistical lifting, but they ONLY return raw evidence — numbers,
  facts, and data. They NEVER return a classification, score label,
  opinion, or verdict. The Tier 3 LLM is the sole "Judge."
"""

import math
import re
from datetime import datetime
import numpy as np
import pandas as pd
from langchain_core.tools import tool

from src.data_loader import CITIZEN_DB, LOCATIONS_DF, TRANSACTIONS_DF, INDEXED_SMS, INDEXED_MAILS


# ---------------------------------------------------------------------------
# Tool 1: Static citizen profile
# ---------------------------------------------------------------------------
@tool
def get_citizen_profile(biotag: str) -> str:
    """Fetch the static baseline profile for a citizen from local data.

    Returns the citizen's demographic info (name, age, city, job), their associated
    email/phone, and their full behavioral persona description.
    """
    user = CITIZEN_DB.get(biotag)
    if user is None:
        return f"No user found with biotag: {biotag}"

    profile = (
        f"=== Citizen Profile: {biotag} ===\n"
        f"Name: {user.get('first_name', '?')} {user.get('last_name', '?')}\n"
        f"Birth Year: {user.get('birth_year')}\n"
        f"Job: {user.get('job', 'Unknown')} (Salary: {user.get('salary')} EUR/GBP)\n"
        f"Residence: {user.get('residence', {}).get('city', '?')}\n"
        f"Mapped Phone: {user.get('phone')}\n"
        f"Mapped Email: {user.get('email')}\n"
        f"\n--- Persona Description ---\n"
        f"{user.get('description', 'No description available.')}\n"
    )
    return profile


# ---------------------------------------------------------------------------
# Tool 2: Transaction History
# ---------------------------------------------------------------------------
@tool
def get_transaction_history(biotag: str) -> str:
    """Aggregate ALL transaction events for a citizen.

    Returns every transaction (as sender or recipient) as a compact Markdown table
    so no fraud is missed due to truncation. The full transaction_id UUID is shown
    so the auditor can copy it directly into the fraudulent_transaction_ids field.
    """
    if TRANSACTIONS_DF.empty:
        return "No transaction data available."

    user_tx = TRANSACTIONS_DF[
        (TRANSACTIONS_DF["sender_id"] == biotag) |
        (TRANSACTIONS_DF["recipient_id"] == biotag)
    ].copy().sort_values("timestamp")

    if user_tx.empty:
        return f"No transactions found for {biotag}."

    outgoing = user_tx[user_tx["sender_id"] == biotag]
    incoming = user_tx[user_tx["recipient_id"] == biotag]

    lines = [
        f"=== Full Transaction Ledger: {biotag} ===",
        f"Total: {len(user_tx)} | Outgoing: {len(outgoing)} | Incoming: {len(incoming)}",
        "",
        "| # | transaction_id | timestamp | dir | type | amount | location | counterparty | description |",
        "|---|----------------|-----------|-----|------|--------|----------|--------------|-------------|",
    ]

    for i, (_, tx) in enumerate(user_tx.iterrows(), 1):
        direction = "OUT" if tx["sender_id"] == biotag else "IN"
        counterparty = tx["recipient_id"] if direction == "OUT" else tx["sender_id"]
        loc = tx.get("location", "")
        loc = "" if pd.isna(loc) or str(loc) == "nan" else str(loc)
        desc = tx.get("description", "")
        desc = "" if pd.isna(desc) or str(desc) == "nan" else str(desc)[:50]
        ts = str(tx["timestamp"])[:16]
        lines.append(
            f"| {i} | {tx['transaction_id']} | {ts} | {direction} "
            f"| {tx['transaction_type']} | {tx['amount']:.2f} "
            f"| {loc} | {counterparty} | {desc} |"
        )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tool 3: Communication Logs (SMS & Email)
# ---------------------------------------------------------------------------
@tool
def get_communication_logs(biotag: str) -> str:
    """Fetch recent SMS and Email communication logs linked to the citizen.
    
    Returns stripped, concise previews of the 10 most recent logs.
    """
    lines = [f"=== Communication Logs: {biotag} ==="]
    
    # 1. Fetch from fast indexes
    my_sms = INDEXED_SMS.get(biotag, [])[-5:]  # Top 5 most recent SMS
    my_mails = INDEXED_MAILS.get(biotag, [])[-5:] # Top 5 most recent Emails
    
    lines.append("\n--- Recent SMS Logs ---")
    if not my_sms:
        lines.append("No SMS logs found.")
    for sms in my_sms:
        text = sms.get("sms", "").strip()
        lines.append(f"LOG:\n{text}\n")
        
    lines.append("\n--- Recent Email Logs ---")
    if not my_mails:
        lines.append("No Email logs found.")
    for mail in my_mails:
        raw_text = mail.get("mail", "")
        # Extract Subject line if present
        subject = "No Subject"
        for line in raw_text.splitlines():
            if line.startswith("Subject:"):
                subject = line
                break
                
        # Strip HTML markup using Regex
        clean_text = re.sub(r'<[^>]+>', ' ', raw_text)
        # Collapse multiple spaces and newlines
        clean_text = re.sub(r'\s+', ' ', clean_text)
        
        # We start the snippet after the HTTP/MIME headers
        # Usually headers end with double newline, but stripping collapsed them
        preview = clean_text[:300] + ("..." if len(clean_text) > 300 else "")
        lines.append(f"{subject}\nPREVIEW: {preview.strip()}\n")
        
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tool 4: Impossible travel check (Haversine + velocity)
# ---------------------------------------------------------------------------
def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance in km between two GPS points."""
    R = 6371.0  # Earth radius in km
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


@tool
def check_impossible_travel(biotag: str) -> str:
    """Evaluate consecutive GPS pings for a citizen and compute travel
    velocity between each pair using fast Pandas vectorization.
    """
    if LOCATIONS_DF.empty:
        return "No location data available."

    df = LOCATIONS_DF[LOCATIONS_DF["biotag"] == biotag].copy()
    if len(df) < 2:
        return f"Insufficient location data for {biotag} ({len(df)} points)."

    df = df.sort_values("timestamp").reset_index(drop=True)

    # Vectorized shift for previous rows
    df["prev_lat"] = df["lat"].shift(1)
    df["prev_lng"] = df["lng"].shift(1)
    df["prev_timestamp"] = df["timestamp"].shift(1)
    df["prev_city"] = df["city"].shift(1)
    df = df.dropna(subset=["prev_lat"])

    # Vectorized Haversine distance
    R = 6371.0
    dlat = np.radians(df["lat"] - df["prev_lat"])
    dlon = np.radians(df["lng"] - df["prev_lng"])
    a = (np.sin(dlat / 2) ** 2 +
         np.cos(np.radians(df["prev_lat"])) * np.cos(np.radians(df["lat"])) * np.sin(dlon / 2) ** 2)
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    df["distance_km"] = R * c

    # Vectorized Time Delta (Hours) & Velocity
    df["time_hours"] = (df["timestamp"] - df["prev_timestamp"]).dt.total_seconds() / 3600.0
    df["velocity_kmh"] = np.where(df["time_hours"] > 0, df["distance_km"] / df["time_hours"], float("inf"))

    # Get top 10 fastest movements
    top_movements = df.sort_values("velocity_kmh", ascending=False).head(10)

    lines = [
        f"=== Travel Analysis: {biotag} ===",
        f"Total consecutive movements analyzed: {len(df)}",
        f"Max velocity observed: {round(df['velocity_kmh'].max(), 2)} km/h\n",
        f"Top fastest movements:"
    ]
    
    for j, (_, m) in enumerate(top_movements.iterrows(), 1):
        lines.append(
            f"  {j}. {m['prev_city']} -> {m['city']} | "
            f"dist={round(m['distance_km'],2)}km, time={round(m['time_hours'],2)}h, "
            f"velocity={round(m['velocity_kmh'],2)}km/h "
            f"({m['prev_timestamp']} -> {m['timestamp']})"
        )

    # Averages
    valid_v = df.loc[df["velocity_kmh"] != float("inf"), "velocity_kmh"]
    if not valid_v.empty:
        lines.append(f"\nAverage velocity: {round(valid_v.mean(), 2)} km/h")
        lines.append(f"Median velocity: {round(valid_v.median(), 2)} km/h")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tool 5: Transaction/Physical Location Cross-Reference
# ---------------------------------------------------------------------------
@tool
def cross_reference_transaction_locations(biotag: str) -> str:
    """Compare the city location of transactions with the physical GPS ping
    of the user's device found closest to the transaction timestamp.
    
    This is critical for detecting Stolen Cards or Account Takeovers,
    where a transaction occurs in one city while the device is in another.
    """
    if TRANSACTIONS_DF.empty or LOCATIONS_DF.empty:
        return "Missing data to perform cross-reference."
        
    # 1. Filter and ensure sorting
    user_tx = TRANSACTIONS_DF[TRANSACTIONS_DF["sender_id"] == biotag].copy()
    locs = LOCATIONS_DF[LOCATIONS_DF["biotag"] == biotag].copy()
    
    if user_tx.empty or locs.empty:
        return f"Insufficient data for {biotag}."
        
    user_tx = user_tx.sort_values("timestamp")
    locs = locs.sort_values("timestamp")
    
    # 2. Vectorized Nearest Neighbor Join
    # Finds the ping nearest in time (within 1 day) for every transaction
    merged = pd.merge_asof(
        user_tx, 
        locs[["timestamp", "city"]].rename(columns={"city": "device_city"}), 
        on="timestamp", 
        direction="nearest", 
        tolerance=pd.Timedelta("1D")
    )
    
    lines = [f"=== Location/Transaction Cross-Reference: {biotag} ==="]
    
    discrepancies_found = 0
    # Merged has only the transactions for this user + the nearest device_city
    for _, tx in merged.iterrows():
        tx_loc = tx.get("location")
        if pd.isna(tx_loc) or not tx_loc or tx_loc == "nan":
            continue
            
        device_city = tx.get("device_city", "UNKNOWN")
        if pd.isna(device_city): device_city = "UNKNOWN"
            
        # Check if tx_loc is in device_city or vice versa
        is_match = (tx_loc.lower() in device_city.lower()) or (device_city.lower() in tx_loc.lower())
        
        lines.append(f"ID: {tx['transaction_id']} | TX at '{tx_loc}' | Device at '{device_city}' ([{tx['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}])")
        if not is_match and device_city != "UNKNOWN":
            discrepancies_found += 1
                
    if discrepancies_found > 0:
        lines.insert(1, f"WARNING: Found {discrepancies_found} transaction locations that DO NOT match device ping proximity.")
    else:
        lines.insert(1, "No obvious city-name discrepancies found.")
        
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Export all tools as a list for easy binding
# ---------------------------------------------------------------------------
ALL_TOOLS = [
    get_citizen_profile,
    get_transaction_history,
    get_communication_logs,
    check_impossible_travel,
    cross_reference_transaction_locations,
]
