"""
Data loader for the Multi-Agent Fraud Detection pipeline.

Loads all datasets for the active challenge level and builds:
  - TRANSACTIONS_DF  : pandas DataFrame of all transactions
  - LOCATIONS_DF     : pandas DataFrame of GPS pings
  - CITIZEN_DB       : dict[biotag -> citizen profile dict]
  - ALL_BIOTAGS      : sorted list of all citizen biotags
  - INDEXED_SMS      : dict[biotag -> list of SMS dicts]
  - INDEXED_MAILS    : dict[biotag -> list of mail dicts]

Entity Linking Strategy
-----------------------
Both `sms.json` and `mails.json` contain ONLY a single text field (no User ID key).
The mapping approach uses the headers embedded inside the text:

  SMS   → parse `To: +PHONE` from the sms text header.
           Build phone→biotag via IBAN→biotag cross-reference in transactions.csv,
           confirmed by matching the citizen's first name in the SMS body.
           This uses ONLY the To: header line — not arbitrary body text — to
           prevent phishing-injected phone numbers from spoofing identity.

  Email → parse `To: "Full Name" <email@address>` from the mail header.
           Build email→biotag by matching the full name to users.json.
"""

import json
import pathlib
import re
import logging
from typing import Dict, List, Any

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1. Resolve active data directory via environment variable or default
# ---------------------------------------------------------------------------
import os

_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent

# Allow overriding the dataset via env var (e.g. DATA_DIR=data/deus_ex_train)
_DATA_DIR = _PROJECT_ROOT / os.getenv("DATA_DIR", "data/the_truman_show_train")
logger.info(f"[DataLoader] Using dataset: {_DATA_DIR}")


# ---------------------------------------------------------------------------
# 2. Load Raw Files
# ---------------------------------------------------------------------------
def _load_json(filename: str) -> List[Dict]:
    path = _DATA_DIR / filename
    if not path.exists():
        logger.warning(f"[DataLoader] File not found: {path}")
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# Transactions
_tx_path = _DATA_DIR / "transactions.csv"
if _tx_path.exists():
    TRANSACTIONS_DF = pd.read_csv(_tx_path)
    TRANSACTIONS_DF["timestamp"] = pd.to_datetime(TRANSACTIONS_DF["timestamp"], errors="coerce")
    TRANSACTIONS_DF = TRANSACTIONS_DF.sort_values("timestamp").reset_index(drop=True)
else:
    TRANSACTIONS_DF = pd.DataFrame()
    logger.warning("[DataLoader] transactions.csv not found — TRANSACTIONS_DF is empty.")

# GPS Locations
_loc_path = _DATA_DIR / "locations.json"
if _loc_path.exists():
    LOCATIONS_DF = pd.read_json(_loc_path)
    LOCATIONS_DF["timestamp"] = pd.to_datetime(LOCATIONS_DF["timestamp"], errors="coerce")
    LOCATIONS_DF = LOCATIONS_DF.sort_values(["biotag", "timestamp"]).reset_index(drop=True)
else:
    LOCATIONS_DF = pd.DataFrame()
    logger.warning("[DataLoader] locations.json not found — LOCATIONS_DF is empty.")

USERS_RAW: List[Dict] = _load_json("users.json")
SMS_LIST: List[Dict] = _load_json("sms.json")
MAILS_LIST: List[Dict] = _load_json("mails.json")


# ---------------------------------------------------------------------------
# 3. Entity Linking — build CITIZEN_DB
# ---------------------------------------------------------------------------
CITIZEN_DB: Dict[str, Dict[str, Any]] = {}

# Regex patterns (header-scoped only — never matches body URLs)
_TO_PHONE_RE = re.compile(r'(?m)^To:\s*\+(\d{7,15})')          # SMS To: header
_TO_EMAIL_RE = re.compile(r'(?m)^To:.*?<([^>]+@[^>]+)>')       # Mail To: header


def _build_citizen_db() -> None:
    """
    Link every user in users.json to their biotag (via IBAN → transactions),
    phone (via SMS To: header), and email (via Mail To: header).
    """
    if TRANSACTIONS_DF.empty:
        logger.warning("[DataLoader] Cannot build CITIZEN_DB — transactions empty.")
        return

    # Step A: IBAN → biotag
    iban_to_biotag: Dict[str, str] = {}
    for _, row in TRANSACTIONS_DF[["sender_iban", "sender_id"]].dropna().drop_duplicates().iterrows():
        iban_to_biotag[row["sender_iban"]] = row["sender_id"]
    for _, row in TRANSACTIONS_DF[["recipient_iban", "recipient_id"]].dropna().drop_duplicates().iterrows():
        if row["recipient_iban"] not in iban_to_biotag:
            iban_to_biotag[row["recipient_iban"]] = row["recipient_id"]

    # Step B: phone → biotag (from SMS To: header — only the To: line, not body)
    # We build: phone → set of first-names mentioned in SMS sent to that phone
    # Then cross-reference with users to confirm identity.
    phone_to_names: Dict[str, Dict[str, int]] = {}
    _name_in_body_re = re.compile(r'\bMessage:.*', re.DOTALL)
    for sms in SMS_LIST:
        text = sms.get("sms", "")
        to_m = _TO_PHONE_RE.search(text)
        if not to_m:
            continue
        phone = "+" + to_m.group(1)
        # Count first-name mentions in the message body only (after "Message:" line)
        body_match = _name_in_body_re.search(text)
        body = body_match.group(0) if body_match else text
        for u in USERS_RAW:
            fname = u.get("first_name", "")
            if fname and fname in body:
                if phone not in phone_to_names:
                    phone_to_names[phone] = {}
                phone_to_names[phone][fname] = phone_to_names[phone].get(fname, 0) + 1

    # Resolve phone → first_name (majority vote)
    phone_to_fname: Dict[str, str] = {}
    for phone, name_counts in phone_to_names.items():
        phone_to_fname[phone] = max(name_counts, key=name_counts.get)

    # Build reverse: first_name → phone (assuming unique per dataset)
    fname_to_phone: Dict[str, str] = {}
    for phone, fname in phone_to_fname.items():
        if fname not in fname_to_phone:
            fname_to_phone[fname] = phone

    # Step C: email → (first_name, last_name) from Mail To: header
    fname_lname_to_email: Dict[str, str] = {}
    for mail in MAILS_LIST:
        text = mail.get("mail", "")
        email_m = _TO_EMAIL_RE.search(text)
        if not email_m:
            continue
        email = email_m.group(1).strip()
        # Match to full name in the To: line
        to_line = ""
        for line in text.splitlines():
            if line.startswith("To:"):
                to_line = line
                break
        for u in USERS_RAW:
            full_name = f'{u["first_name"]} {u["last_name"]}'
            if full_name in to_line:
                fname_lname_to_email[full_name] = email
                break

    # Step D: Assemble CITIZEN_DB
    for u in USERS_RAW:
        iban = u.get("iban", "")
        fname = u.get("first_name", "")
        lname = u.get("last_name", "")
        full_name = f"{fname} {lname}"

        biotag = iban_to_biotag.get(iban)
        if not biotag:
            logger.warning(f"[DataLoader] No biotag found for {full_name} (IBAN: {iban})")
            continue

        CITIZEN_DB[biotag] = {
            "biotag": biotag,
            "first_name": fname,
            "last_name": lname,
            "birth_year": u.get("birth_year"),
            "salary": u.get("salary"),
            "job": u.get("job"),
            "iban": iban,
            "residence": u.get("residence", {}),
            "description": u.get("description", ""),
            "phone": fname_to_phone.get(fname, "UNKNOWN"),
            "email": fname_lname_to_email.get(full_name, "UNKNOWN"),
        }

    logger.info(f"[DataLoader] CITIZEN_DB built: {len(CITIZEN_DB)} citizens.")


_build_citizen_db()

ALL_BIOTAGS: List[str] = sorted(CITIZEN_DB.keys())


# ---------------------------------------------------------------------------
# 4. Communication Indexes
# ---------------------------------------------------------------------------
INDEXED_SMS: Dict[str, List[Dict]] = {b: [] for b in CITIZEN_DB}
INDEXED_MAILS: Dict[str, List[Dict]] = {b: [] for b in CITIZEN_DB}


def _build_communication_indexes() -> None:
    """
    Index SMS and emails by citizen biotag.

    SMS:   keyed by the To: phone header → phone_to_biotag lookup.
    Email: keyed by the To: email header → email_to_biotag lookup.
    """
    # Reverse maps from citizen data
    phone_to_biotag = {
        c["phone"]: b for b, c in CITIZEN_DB.items() if c["phone"] != "UNKNOWN"
    }
    email_to_biotag = {
        c["email"]: b for b, c in CITIZEN_DB.items() if c["email"] != "UNKNOWN"
    }

    # Index SMS — use ONLY the To: header phone, never body content
    for sms in SMS_LIST:
        text = sms.get("sms", "")
        to_m = _TO_PHONE_RE.search(text)
        if not to_m:
            continue
        phone = "+" + to_m.group(1)
        biotag = phone_to_biotag.get(phone)
        if biotag:
            INDEXED_SMS[biotag].append(sms)

    # Index Emails — use ONLY the To: header email address
    for mail in MAILS_LIST:
        text = mail.get("mail", "")
        email_m = _TO_EMAIL_RE.search(text)
        if not email_m:
            continue
        email = email_m.group(1).strip()
        biotag = email_to_biotag.get(email)
        if biotag:
            INDEXED_MAILS[biotag].append(mail)

    sms_total = sum(len(v) for v in INDEXED_SMS.values())
    mail_total = sum(len(v) for v in INDEXED_MAILS.values())
    logger.info(f"[DataLoader] SMS index: {sms_total} entries. Mail index: {mail_total} entries.")


_build_communication_indexes()
