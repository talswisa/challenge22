
import re
import os
import unicodedata
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime, date, time, timedelta, timezone

import pandas as pd

# Accept both "." and "/" as date separators and 2- or 4-digit years.
DATE_TIME_RE = re.compile(
    r"^(\d{1,2})[./](\d{1,2})[./](\d{2,4}),\s+(\d{1,2}):(\d{2})\s+-\s+(.*)$"
)

# "Name: Message" split
MSG_SPLIT_RE = re.compile(r"^(.*?):\s(.*)$")

# Normalize invisible RTL characters from WhatsApp exports (LRM, RLM, etc.)
def normalize_text(s: str) -> str:
    # remove *all* Unicode control/format chars
    s = "".join(ch for ch in s if unicodedata.category(ch)[0] != "C")
    # collapse whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s

def normalize_name(s: str) -> str:
    return normalize_text(s)

def parse_line_datetime(header: str) -> Optional[Tuple[datetime, str]]:
    m = DATE_TIME_RE.match(header)
    if not m:
        return None
    d, mo, y, hh, mm, tail = m.groups()
    y = int(y)
    if y < 100:
        y += 2000
    try:
        dt = datetime(year=y, month=int(mo), day=int(d), hour=int(hh), minute=int(mm))
    except ValueError:
        return None
    return dt, tail

# Expanded system keywords to match newer WhatsApp exports (Hebrew)
SYSTEM_KEYWORDS = {
    "left": ["יצא/ה"],
    "joined": ["הצטרף/ה לקבוצה"],
    "added": ["צירף/ה את", "צירפת את", "צורפת על ידי"],
    "removed": ["הסיר/ה את"],
    "settings": ["שינית את", "הגדרות הקבוצה השתנו", "עכשיו הקבוצה בניהולך"],
    "pinned": ["הודעה הוצמדה", "הודעה הוצמדה על ידי"],
    "photo": ["שינית את תמונת הקבוצה"],
    "description": ["שינית את תיאור הקבוצה"],
    "admins_only": ["כך שרק מנהלי הקבוצה"],
    "media_omitted": ["<המדיה לא נכללה>", "המדיה לא נכללה"],
    "group_created": ["הקבוצה", "נוצרה על ידי"],
    "name_changed": ["שם הקבוצה", "השתנה על ידי", "ועכשיו היא נקראת"],
    "security_code": ["קוד האבטחה", "שונה."],
}

def detect_system_event(text: str) -> Optional[str]:
    t = normalize_text(text)
    # Specific phrase pairs
    if "שם הקבוצה" in t and ("השתנה על ידי" in t or "ועכשיו היא נקראת" in t):
        return "name_changed"
    if "הקבוצה" in t and "נוצרה על ידי" in t:
        return "group_created"
    if "הודעה הוצמדה" in t:
        return "pinned"
    if "עכשיו הקבוצה בניהולך" in t:
        return "settings"
    if "קוד האבטחה" in t and "שונה" in t:
        return "security_code"

    # Generic matching
    for key, phrases in SYSTEM_KEYWORDS.items():
        for p in phrases:
            if p in t:
                return key
    return None

def read_chat(path: str, challenge_label: Optional[str] = None) -> pd.DataFrame:
    """
    Parse a WhatsApp exported chat .txt file into a dataframe with columns:
    ['challenge', 'timestamp', 'date', 'hour', 'sender', 'message', 'msg_type', 'sys_event']
    msg_type in {'user', 'system'}
    """
    records = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw_lines = f.read().splitlines()

    current = None
    for line in raw_lines:
        # New message/system header?
        dt_tail = parse_line_datetime(line)
        if dt_tail:
            # Flush previous
            if current is not None:
                records.append(current)
            dt, tail = dt_tail

            # User vs system
            m = MSG_SPLIT_RE.match(tail)
            if m:
                sender = normalize_name(m.group(1))
                msg = m.group(2)
                current = {
                    "timestamp": dt,
                    "sender": sender,
                    "message": msg,
                    "msg_type": "user",
                    "sys_event": None,
                }
            else:
                sys_event = detect_system_event(tail)
                current = {
                    "timestamp": dt,
                    "sender": None,
                    "message": normalize_text(tail),
                    "msg_type": "system",
                    "sys_event": sys_event,
                }
        else:
            # Continuation of previous message
            if current is None:
                continue
            current["message"] = (current["message"] + "\n" + line) if current["message"] else line

    # flush last
    if current is not None:
        records.append(current)

    df = pd.DataFrame.from_records(records)
    if df.empty:
        df = pd.DataFrame(columns=["timestamp","sender","message","msg_type","sys_event"])

    if not challenge_label:
        challenge_label = os.path.splitext(os.path.basename(path))[0]
    df.insert(0, "challenge", challenge_label)

    if not df.empty:
        ts = pd.to_datetime(df["timestamp"])
        df["date"] = ts.dt.date
        df["hour"] = ts.dt.hour.astype("Int64")

    # Extract 'actor' for system actions (who added/removed/etc.) when parsable
    actor = []
    for _, row in df.iterrows():
        if row["msg_type"] == "system" and isinstance(row["message"], str):
            text = row["message"]
            # Heuristic: actor is text before the keyword when present
            found = None
            for key, phrases in SYSTEM_KEYWORDS.items():
                for p in phrases:
                    if p in text:
                        before = text.split(p, 1)[0].strip()
                        if before:
                            found = normalize_name(before)
                        break
                if found:
                    break
            actor.append(found)
        else:
            actor.append(None)
    df["system_actor"] = actor

    return df

def load_multiple(paths: List[str]) -> pd.DataFrame:
    parts = []
    for p in paths:
        parts.append(read_chat(p))
    if not parts:
        return pd.DataFrame(columns=["challenge","timestamp","sender","message","msg_type","sys_event","date","hour","system_actor"])
    df = pd.concat(parts, ignore_index=True)

    # Compute challenge start (for sorting/index)
    starts = df.groupby("challenge")["timestamp"].min().sort_values()
    order = {ch: i for i, ch in enumerate(starts.index, start=1)}
    df["challenge_index"] = df["challenge"].map(order)
    return df
