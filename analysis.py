
from typing import Dict, List, Optional, Iterable, Tuple
import pandas as pd
import numpy as np
import re
from datetime import datetime, timedelta

def apply_roles(df: pd.DataFrame, roles: Dict[str,str]) -> pd.DataFrame:
    df = df.copy()
    df["role"] = df["sender"].map(roles)
    df["actor_role"] = df["system_actor"].map(roles)
    df["role"] = df["role"].fillna("participant")
    return df

def members_who_left_events(df: pd.DataFrame) -> pd.DataFrame:
    left = df[(df["msg_type"]=="system") & (df["sys_event"]=="left")]
    return left.groupby("challenge_index").agg(
        challenge=("challenge","first"),
        left_events=("message","count")
    ).reset_index().sort_values("challenge_index")

def members_who_left_unique(df: pd.DataFrame) -> pd.DataFrame:
    # naive unique by exact message text; works reasonably with WhatsApp exports
    left = df[(df["msg_type"]=="system") & (df["sys_event"]=="left")]
    # try to extract the phone/name that left (part after spaces then ' יצא/ה')
    who = left["message"].str.replace(r"\s*יצא/ה.*$", "", regex=True)
    agg = left.assign(who=who).groupby(["challenge_index"])["who"].nunique().reset_index(name="left_people_unique")
    agg["challenge"] = df.groupby("challenge_index")["challenge"].first().values
    return agg.sort_values("challenge_index")

def messages_per_group_per_challenge(df: pd.DataFrame, include_system: bool=False) -> pd.DataFrame:
    data = df.copy()
    if not include_system:
        data = data[data["msg_type"]=="user"]
    grp = data.groupby(["challenge_index","role"]).size().reset_index(name="messages")
    pivot = grp.pivot(index="challenge_index", columns="role", values="messages").fillna(0).astype(int)
    pivot["challenge"] = df.groupby("challenge_index")["challenge"].first()
    return pivot.reset_index().sort_values("challenge_index")

def unique_senders_per_group(df: pd.DataFrame) -> pd.DataFrame:
    user = df[df["msg_type"]=="user"].copy()
    agg = user.groupby(["challenge_index","role"])["sender"].nunique().reset_index(name="unique_senders")
    pivot = agg.pivot(index="challenge_index", columns="role", values="unique_senders").fillna(0).astype(int)
    pivot["challenge"] = df.groupby("challenge_index")["challenge"].first()
    return pivot.reset_index().sort_values("challenge_index")

def total_messages_per_challenge(df: pd.DataFrame, include_system: bool=True) -> pd.DataFrame:
    data = df if include_system else df[df["msg_type"]=="user"]
    agg = data.groupby("challenge_index").size().reset_index(name="total_messages")
    agg["challenge"] = df.groupby("challenge_index")["challenge"].first().values
    return agg.sort_values("challenge_index")

def daily_activity(df: pd.DataFrame, restrict_roles: Optional[Iterable[str]] = None, include_system: bool=False) -> pd.DataFrame:
    msgs = df.copy()
    msgs = msgs if include_system else msgs[msgs["msg_type"]=="user"]
    if restrict_roles:
        msgs = msgs[msgs["role"].isin(restrict_roles)]
    agg = msgs.groupby(["challenge_index","date"]).size().reset_index(name="messages")
    return agg.sort_values(["challenge_index","date"])

def hourly_activity(df: pd.DataFrame, restrict_roles: Optional[Iterable[str]] = None, include_system: bool=False) -> pd.DataFrame:
    msgs = df.copy()
    msgs = msgs if include_system else msgs[msgs["msg_type"]=="user"]
    if restrict_roles:
        msgs = msgs[msgs["role"].isin(restrict_roles)]
    agg = msgs.groupby(["challenge_index","hour"]).size().reset_index(name="messages")
    return agg.sort_values(["challenge_index","hour"])

def _full_hour_grid(ch_index: int, dates: pd.Series) -> pd.MultiIndex:
    hours = pd.Index(range(24), name="hour")
    udates = pd.Index(sorted(set(dates)), name="date")
    return pd.MultiIndex.from_product([[ch_index], udates, hours], names=["challenge_index","date","hour"])

def hourly_activity_aggregated(df: pd.DataFrame, restrict_roles: Optional[Iterable[str]] = None, include_system: bool=False) -> pd.DataFrame:
    """
    Average number of messages per hour *per day*.
    This version includes zero-message hours by building a full day×hour grid.
    """
    msgs = df.copy()
    msgs = msgs if include_system else msgs[msgs["msg_type"]=="user"]
    if restrict_roles:
        msgs = msgs[msgs["role"].isin(restrict_roles)]
    if msgs.empty:
        return pd.DataFrame(columns=["challenge_index","hour","messages_per_day"])

    out = []
    for ch, sub in msgs.groupby("challenge_index"):
        grid = _full_hour_grid(ch, sub["date"])
        per_day = sub.groupby(["challenge_index","date","hour"]).size()
        filled = per_day.reindex(grid, fill_value=0).reset_index(name="messages")
        avg = filled.groupby(["challenge_index","hour"])["messages"].mean().reset_index(name="messages_per_day")
        out.append(avg)
    return pd.concat(out, ignore_index=True).sort_values(["challenge_index","hour"])

def extract_date_from_challenge_name(challenge_name: str) -> Optional[datetime]:
    """
    Extract start date from challenge file name.
    Supports various date formats commonly found in file names.
    """
    # Try different date patterns that might be in file names
    patterns = [
        r'(\d{1,2})[.-](\d{1,2})[.-](\d{4})',  # DD-MM-YYYY or DD.MM.YYYY
        r'(\d{1,2})[.-](\d{1,2})[.-](\d{2})',  # DD-MM-YY or DD.MM.YY  
        r'(\d{4})[.-](\d{1,2})[.-](\d{1,2})',  # YYYY-MM-DD or YYYY.MM.DD
        r'(\d{1,2})/(\d{1,2})/(\d{4})',       # DD/MM/YYYY
        r'(\d{1,2})/(\d{1,2})/(\d{2})',       # DD/MM/YY
        r'(\d{4})/(\d{1,2})/(\d{1,2})',       # YYYY/MM/DD
        r'(\d{1,2})_(\d{1,2})_(\d{4})',       # DD_MM_YYYY
        r'(\d{1,2})_(\d{1,2})_(\d{2})',       # DD_MM_YY
        r'(\d{4})_(\d{1,2})_(\d{1,2})',       # YYYY_MM_DD
    ]
    
    for pattern in patterns:
        match = re.search(pattern, challenge_name)
        if match:
            parts = [int(x) for x in match.groups()]
            try:
                # Handle 2-digit years by converting to 4-digit
                if len(str(parts[2])) == 2:  # Year is 2-digit, assume 20XX
                    year = 2000 + parts[2]
                    # Try DD/MM/YY format first
                    return datetime(year, parts[1], parts[0])
                elif len(str(parts[0])) == 4:  # Year first (YYYY-MM-DD)
                    return datetime(parts[0], parts[1], parts[2])
                elif len(str(parts[2])) == 4:  # Year last (DD/MM/YYYY)
                    # Try DD/MM/YYYY format first
                    return datetime(parts[2], parts[1], parts[0])
                else:
                    continue
            except ValueError:
                # Try swapping day/month if first attempt fails
                try:
                    if len(str(parts[2])) == 2:  # 2-digit year, try MM/DD/YY
                        year = 2000 + parts[2]
                        return datetime(year, parts[0], parts[1])
                    elif len(str(parts[2])) == 4:  # 4-digit year, try MM/DD/YYYY
                        return datetime(parts[2], parts[0], parts[1])
                except ValueError:
                    continue
    
    return None

def get_challenge_date_bounds(df: pd.DataFrame, challenge_index: int) -> Tuple[Optional[datetime], Optional[datetime]]:
    """
    Get the default start and end dates for a challenge.
    Start date is extracted from the challenge name, end date is start + 22 days.
    If extraction fails, use the actual first message date.
    """
    challenge_data = df[df["challenge_index"] == challenge_index]
    if challenge_data.empty:
        return None, None
    
    challenge_name = challenge_data["challenge"].iloc[0]
    
    # Try to extract date from challenge name
    start_date = extract_date_from_challenge_name(challenge_name)
    
    # If extraction fails, use the first message date
    if start_date is None:
        first_message = challenge_data["timestamp"].min()
        start_date = pd.to_datetime(first_message).to_pydatetime()
    
    # End date is 22 days after start
    end_date = start_date + timedelta(days=22)
    
    return start_date, end_date

def filter_by_date_range(df: pd.DataFrame, challenge_index: int, start_date: datetime, end_date: datetime) -> pd.DataFrame:
    """
    Filter dataframe to include only messages within the specified date range for a specific challenge.
    """
    # Convert dates to pandas datetime for comparison
    start_pd = pd.Timestamp(start_date.date())
    end_pd = pd.Timestamp(end_date.date())
    
    # Filter the specific challenge within the date range
    mask = (
        (df["challenge_index"] != challenge_index) |  # Keep other challenges unchanged
        ((df["challenge_index"] == challenge_index) & 
         (pd.to_datetime(df["date"]) >= start_pd) & 
         (pd.to_datetime(df["date"]) <= end_pd))
    )
    
    return df[mask]

def get_outlier_cutoff_date(df: pd.DataFrame, challenge_index: int, percentile: float = 99.0) -> Optional[pd.Timestamp]:
    """
    Find the date cutoff that includes the specified percentile of messages for a challenge.
    Returns None if not enough data.
    """
    challenge_data = df[df["challenge_index"] == challenge_index].copy()
    if challenge_data.empty:
        return None
    
    # Count messages per day
    daily_counts = challenge_data.groupby("date").size().reset_index(name="count")
    daily_counts = daily_counts.sort_values("date")
    
    # Calculate cumulative percentage
    total_messages = daily_counts["count"].sum()
    daily_counts["cumulative"] = daily_counts["count"].cumsum()
    daily_counts["cumulative_pct"] = (daily_counts["cumulative"] / total_messages) * 100
    
    # Find the cutoff date
    cutoff_row = daily_counts[daily_counts["cumulative_pct"] <= percentile].tail(1)
    if cutoff_row.empty:
        return None
    
    return pd.Timestamp(cutoff_row["date"].iloc[0])

def filter_outlier_dates(df: pd.DataFrame, challenge_index: int, percentile: float = 99.0) -> pd.DataFrame:
    """
    Filter out outlier dates that are beyond the specified percentile of message activity.
    """
    cutoff_date = get_outlier_cutoff_date(df, challenge_index, percentile)
    if cutoff_date is None:
        return df
    
    filtered = df[(df["challenge_index"] != challenge_index) | (df["date"] <= cutoff_date.date())]
    return filtered

def get_challenge_start_dates(df: pd.DataFrame) -> Dict[int, str]:
    """
    Get formatted start dates for all challenges to use as labels.
    Returns a mapping from challenge_index to formatted date string.
    """
    challenge_dates = {}
    
    for challenge_index in df["challenge_index"].unique():
        start_date, _ = get_challenge_date_bounds(df, challenge_index)
        if start_date:
            # Format as DD/MM/YYYY for display
            date_str = start_date.strftime("%d/%m/%Y")
        else:
            # Fallback to challenge name if date extraction fails
            challenge_name = df[df["challenge_index"] == challenge_index]["challenge"].iloc[0]
            date_str = challenge_name
        
        challenge_dates[challenge_index] = date_str
    
    return challenge_dates

def average_over_challenges(df: pd.DataFrame, challenges: List[int], restrict_roles: Optional[Iterable[str]] = None, include_system: bool=False) -> pd.DataFrame:
    msgs = df.copy()
    msgs = msgs if include_system else msgs[msgs["msg_type"]=="user"]
    if restrict_roles:
        msgs = msgs[msgs["role"].isin(restrict_roles)]
    subset = msgs[msgs["challenge_index"].isin(challenges)].copy()
    if subset.empty:
        return pd.DataFrame({"selected_challenges":[challenges], "average_messages_per_day":[0.0]})
    per_day = subset.groupby(["challenge_index","date"]).size().reset_index(name="messages")
    per_ch_day = per_day.groupby("challenge_index")["messages"].mean().reset_index(name="avg_msgs_per_day_per_challenge")
    overall = per_ch_day["avg_msgs_per_day_per_challenge"].mean()
    return pd.DataFrame({"selected_challenges":[challenges], "average_messages_per_day":[overall]})
