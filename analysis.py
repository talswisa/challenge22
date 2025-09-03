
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

def extract_emoji_from_challenge_name(challenge_name: str) -> str:
    """
    Extract emoji from challenge name (e.g., 🩵 or 💜).
    Returns the emoji if found, empty string otherwise.
    """
    import re
    # Look for emoji characters (Unicode ranges for emojis)
    # Including additional ranges for newer emojis like 🩵 (light blue heart)
    emoji_pattern = r'[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF\U00002600-\U000026FF\U00002700-\U000027BF\U0001F900-\U0001F9FF\U0001F018-\U0001F0F5\U0001F200-\U0001F2FF\U0001FA70-\U0001FAFF\U0001F000-\U0001F02F\U0001F0A0-\U0001F0FF\U0001F170-\U0001F251\U0001F300-\U0001F5FF\U0001F600-\U0001F64F\U0001F650-\U0001F67F\U0001F680-\U0001F6FF\U0001F700-\U0001F77F\U0001F780-\U0001F7FF\U0001F800-\U0001F8FF\U0001F900-\U0001F9FF\U0001FA00-\U0001FA6F\U0001FA70-\U0001FAFF\U0001FB00-\U0001FBFF\U0001FC00-\U0001FCFF\U0001FD00-\U0001FDFF\U0001FE00-\U0001FEFF\U0001FF00-\U0001FFFF]'
    matches = re.findall(emoji_pattern, challenge_name)
    return matches[0] if matches else ""

def get_emoji_text_representation(emoji: str) -> str:
    """
    Convert emoji to text representation for better matplotlib compatibility.
    """
    emoji_to_text = {
        '🩵': 'Blue',
        '💜': 'Purple',
        '❤️': 'Red',
        '❤': 'Red',
        '💙': 'Blue',
        '💚': 'Green',
        '🧡': 'Orange',
        '💛': 'Yellow',
        '🖤': 'Black',
        '🤍': 'White',
        '🤎': 'Brown'
    }
    return emoji_to_text.get(emoji, emoji)

def get_emoji_color(emoji: str) -> str:
    """
    Get the color code for an emoji to use in matplotlib.
    """
    emoji_to_color = {
        '🩵': '#5B9BD5',  # Softer blue (less bright)
        '💜': '#9370DB',  # Medium purple
        '❤️': '#DC143C',  # Crimson red
        '❤': '#DC143C',   # Crimson red (without variation selector)
        '💙': '#4169E1',  # Royal blue
        '💚': '#32CD32',  # Lime green
        '🧡': '#FF8C00',  # Dark orange
        '💛': '#FFD700',  # Gold
        '🖤': '#2F2F2F',  # Dark gray
        '🤍': '#F5F5F5',  # White smoke
        '🤎': '#8B4513'   # Saddle brown
    }
    return emoji_to_color.get(emoji, '#000000')  # Default to black

def get_challenge_start_dates(df: pd.DataFrame) -> Dict[int, str]:
    """
    Get formatted start dates for all challenges to use as labels.
    Returns a mapping from challenge_index to formatted date string with emoji.
    """
    challenge_dates = {}
    
    for challenge_index in df["challenge_index"].unique():
        start_date, _ = get_challenge_date_bounds(df, challenge_index)
        challenge_name = df[df["challenge_index"] == challenge_index]["challenge"].iloc[0]
        
        if start_date:
            # Format as DD/MM/YYYY for display
            date_str = start_date.strftime("%d/%m/%Y")
        else:
            # Fallback to challenge name if date extraction fails
            date_str = challenge_name
        
        # Extract and add emoji if present (use text representation for matplotlib compatibility)
        emoji = extract_emoji_from_challenge_name(challenge_name)
        if emoji:
            emoji_text = get_emoji_text_representation(emoji)
            date_str = f"{emoji_text} {date_str}"
        
        challenge_dates[challenge_index] = date_str
    
    return challenge_dates

def get_challenge_colors(df: pd.DataFrame) -> Dict[int, str]:
    """
    Get color mapping for challenges based on their emoji.
    Returns a mapping from challenge_index to color code.
    """
    challenge_colors = {}
    
    for challenge_index in df["challenge_index"].unique():
        challenge_name = df[df["challenge_index"] == challenge_index]["challenge"].iloc[0]
        emoji = extract_emoji_from_challenge_name(challenge_name)
        
        if emoji:
            color = get_emoji_color(emoji)
        else:
            color = '#000000'  # Default to black for challenges without emojis
        
        challenge_colors[challenge_index] = color
    
    return challenge_colors

def get_challenge_colors_with_shades(df: pd.DataFrame) -> Dict[int, str]:
    """
    Get color mapping for challenges with different shades of blue and purple for visualization.
    This is used only for graphs to distinguish between challenges of the same color.
    Returns a mapping from challenge_index to color code.
    """
    challenge_colors = {}
    
    # Define different shades of blue and purple
    blue_shades = [
        '#1E3A8A',  # Dark blue
        '#3B82F6',  # Medium blue
        '#60A5FA',  # Light blue
        '#93C5FD',  # Lighter blue
        '#DBEAFE',  # Very light blue
    ]
    
    purple_shades = [
        '#581C87',  # Dark purple
        '#7C3AED',  # Medium purple
        '#A78BFA',  # Light purple
        '#C4B5FD',  # Lighter purple
        '#EDE9FE',  # Very light purple
    ]
    
    # Get all unique challenges sorted by index
    challenges = sorted(df["challenge_index"].unique())
    
    blue_count = 0
    purple_count = 0
    
    for challenge_index in challenges:
        challenge_name = df[df["challenge_index"] == challenge_index]["challenge"].iloc[0]
        emoji = extract_emoji_from_challenge_name(challenge_name)
        
        if emoji:
            emoji_text = get_emoji_text_representation(emoji)
            
            if 'Blue' in emoji_text:
                # Use different shades of blue
                color = blue_shades[blue_count % len(blue_shades)]
                blue_count += 1
            elif 'Purple' in emoji_text:
                # Use different shades of purple
                color = purple_shades[purple_count % len(purple_shades)]
                purple_count += 1
            else:
                # Fallback to original emoji color for other colors
                color = get_emoji_color(emoji)
        else:
            # Default to a neutral color for challenges without emojis
            color = '#6B7280'  # Gray
        
        challenge_colors[challenge_index] = color
    
    return challenge_colors

def filter_by_colors(df: pd.DataFrame, selected_colors: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Filter dataframe to include only challenges with selected colors.
    If no colors are selected, returns the original dataframe.
    """
    if not selected_colors:
        return df
    
    # Get all challenge colors
    challenge_colors = get_challenge_colors(df)
    
    # Filter challenges by selected colors
    filtered_challenges = []
    for challenge_index, color in challenge_colors.items():
        if color in selected_colors:
            filtered_challenges.append(challenge_index)
    
    # Return filtered dataframe
    return df[df["challenge_index"].isin(filtered_challenges)]

def get_available_colors(df: pd.DataFrame) -> List[str]:
    """
    Get list of all available colors from challenges in the dataframe.
    Returns a list of unique color codes.
    """
    challenge_colors = get_challenge_colors(df)
    return list(set(challenge_colors.values()))

def get_color_display_names() -> Dict[str, str]:
    """
    Get display names for colors to show in the UI.
    Returns a mapping from color code to display name.
    """
    return {
        '#5B9BD5': '🩵 Light Blue',
        '#9370DB': '💜 Purple', 
        '#DC143C': '❤️ Red',
        '#4169E1': '💙 Blue',
        '#32CD32': '💚 Green',
        '#FF8C00': '🧡 Orange',
        '#FFD700': '💛 Yellow',
        '#2F2F2F': '🖤 Black',
        '#F5F5F5': '🤍 White',
        '#8B4513': '🤎 Brown',
        '#000000': '⚫ Default'
    }

def filter_multiple_challenges_by_date_range(df: pd.DataFrame, challenge_indices: List[int]) -> pd.DataFrame:
    """
    Filter dataframe to include only messages within the 22-day challenge period for multiple challenges.
    Uses the same logic as the single challenge explorer.
    """
    filtered_df = df.copy()
    
    for challenge_index in challenge_indices:
        # Get the 22-day date bounds for this challenge
        start_date, end_date = get_challenge_date_bounds(df, challenge_index)
        
        if start_date and end_date:
            # Apply the same filtering logic as filter_by_date_range
            start_pd = pd.Timestamp(start_date.date())
            end_pd = pd.Timestamp(end_date.date())
            
            # Filter this specific challenge within the date range
            mask = (
                (filtered_df["challenge_index"] != challenge_index) |  # Keep other challenges unchanged
                ((filtered_df["challenge_index"] == challenge_index) & 
                 (pd.to_datetime(filtered_df["date"]) >= start_pd) & 
                 (pd.to_datetime(filtered_df["date"]) <= end_pd))
            )
            
            filtered_df = filtered_df[mask]
    
    return filtered_df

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

def generate_comprehensive_report(df: pd.DataFrame, challenge_index: int, roles: Dict[str, str], include_system: bool = False) -> Dict:
    """
    Generate comprehensive report data for a specific challenge.
    Returns a dictionary with all relevant metrics and data for the report.
    """
    # Filter data for the specific challenge
    challenge_data = df[df["challenge_index"] == challenge_index].copy()
    if challenge_data.empty:
        return _empty_report_data()
    
    # Get the 22-day challenge period for consistent analysis
    start_date, end_date = get_challenge_date_bounds(df, challenge_index)
    if start_date and end_date:
        # Filter to the 22-day challenge period
        start_pd = pd.Timestamp(start_date.date())
        end_pd = pd.Timestamp(end_date.date())
        challenge_data_filtered = challenge_data[
            (pd.to_datetime(challenge_data["date"]) >= start_pd) & 
            (pd.to_datetime(challenge_data["date"]) <= end_pd)
        ]
        duration_days = 22  # Standard challenge duration
    else:
        challenge_data_filtered = challenge_data
        duration_days = (challenge_data["date"].max() - challenge_data["date"].min()).days + 1 if not challenge_data.empty else 0
    
    # Basic metrics using filtered data
    total_messages = len(challenge_data_filtered) if include_system else len(challenge_data_filtered[challenge_data_filtered["msg_type"] == "user"])
    
    # Active participants (people who sent at least one message)
    active_participants = challenge_data_filtered[challenge_data_filtered["msg_type"] == "user"]["sender"].nunique()
    
    # Average messages per day
    avg_messages_per_day = total_messages / duration_days if duration_days > 0 else 0
    
    # Role-based metrics using filtered data
    role_counts = {}
    role_messages = {}
    for role in ["manager", "guide", "participant"]:
        role_people = [name for name, r in roles.items() if r == role]
        role_data = challenge_data_filtered[challenge_data_filtered["sender"].isin(role_people)]
        role_counts[role] = len(role_people)
        role_messages[role] = len(role_data) if include_system else len(role_data[role_data["msg_type"] == "user"])
    
    # Top contributors using filtered data
    user_messages = challenge_data_filtered[challenge_data_filtered["msg_type"] == "user"]
    if not user_messages.empty:
        top_contributors = user_messages.groupby("sender").size().reset_index(name="messages")
        top_contributors["role"] = top_contributors["sender"].map(roles).fillna("participant")
        top_contributors = top_contributors.sort_values("messages", ascending=False).head(10)
    else:
        top_contributors = pd.DataFrame(columns=["sender", "messages", "role"])
    
    # Members who left (using filtered data)
    left_events = challenge_data_filtered[(challenge_data_filtered["msg_type"] == "system") & (challenge_data_filtered["sys_event"] == "left")]
    members_left = len(left_events)
    
    # Peak activity hour using filtered data
    if not challenge_data_filtered.empty:
        hourly_activity = challenge_data_filtered.groupby("hour").size()
        peak_hour = hourly_activity.idxmax() if not hourly_activity.empty else 0
    else:
        peak_hour = 0
    
    # Question analysis - count questions asked by participants using filtered data
    questions_asked = 0
    if role_counts["participant"] > 0:
        # Count messages that might be questions (contain "?" or question words)
        participant_messages = challenge_data_filtered[
            (challenge_data_filtered["msg_type"] == "user") & 
            (challenge_data_filtered["sender"].isin([name for name, r in roles.items() if r == "participant"]))
        ]
        
        if not participant_messages.empty:
            # Simple heuristic: count messages that might be questions (contain "?" or question words)
            question_words = ["\\?", "איך", "מה", "מתי", "איפה", "למה", "איזה"]
            potential_questions = participant_messages[
                participant_messages["message"].str.contains("|".join(question_words), case=False, na=False, regex=True)
            ]
            questions_asked = len(potential_questions)
    
    # Daily activity data for visualization using filtered data
    daily_activity_data = challenge_data_filtered.groupby("date").size().reset_index(name="messages")
    daily_activity_data["date"] = pd.to_datetime(daily_activity_data["date"])
    
    # Hourly activity data for visualization using filtered data
    hourly_activity_data = challenge_data_filtered.groupby("hour").size().reset_index(name="messages")
    
    # Extract managers and guides who participated in this challenge
    managers = [name for name, role in roles.items() if role == "manager" and name in challenge_data_filtered["sender"].values]
    guides = [name for name, role in roles.items() if role == "guide" and name in challenge_data_filtered["sender"].values]
    
    # Get challenge dates
    challenge_start_date = start_date.strftime("%d/%m/%Y") if start_date else "Unknown"
    challenge_end_date = end_date.strftime("%d/%m/%Y") if end_date else "Unknown"
    
    # Get group color (emoji)
    challenge_name = challenge_data["challenge"].iloc[0] if not challenge_data.empty else "Unknown"
    group_emoji = extract_emoji_from_challenge_name(challenge_name)
    group_color = get_emoji_text_representation(group_emoji) if group_emoji else "No color"

    return {
        "total_messages": total_messages,
        "active_participants": active_participants,
        "duration_days": duration_days,
        "avg_messages_per_day": avg_messages_per_day,
        "role_counts": role_counts,
        "role_messages": role_messages,
        "top_contributors": top_contributors,
        "members_left": members_left,
        "peak_hour": peak_hour,
        "questions_asked": questions_asked,
        "daily_activity": daily_activity_data,
        "hourly_activity": hourly_activity_data,
        "challenge_name": challenge_name,
        "managers": managers,
        "guides": guides,
        "challenge_start_date": challenge_start_date,
        "challenge_end_date": challenge_end_date,
        "group_color": group_color,
        "group_emoji": group_emoji
    }

def _empty_report_data() -> Dict:
    """Return empty report data structure."""
    return {
        "total_messages": 0,
        "active_participants": 0,
        "duration_days": 0,
        "avg_messages_per_day": 0,
        "role_counts": {"manager": 0, "guide": 0, "participant": 0},
        "role_messages": {"manager": 0, "guide": 0, "participant": 0},
        "top_contributors": pd.DataFrame(columns=["sender", "messages", "role"]),
        "members_left": 0,
        "peak_hour": 0,
        "questions_asked": 0,
        "daily_activity": pd.DataFrame(columns=["date", "messages"]),
        "hourly_activity": pd.DataFrame(columns=["hour", "messages"]),
        "challenge_name": "Unknown",
        "managers": [],
        "guides": [],
        "challenge_start_date": "Unknown",
        "challenge_end_date": "Unknown",
        "group_color": "No color",
        "group_emoji": ""
    }

def analyze_group_entry_exit_events(df: pd.DataFrame, challenge_index: int) -> pd.DataFrame:
    """
    Analyze group entry and exit events for a specific challenge.
    Returns a DataFrame with columns: person, event_type, timestamp, date, hour, multiple_events
    """
    # Filter for the specific challenge and system events
    challenge_data = df[df["challenge_index"] == challenge_index]
    system_events = challenge_data[
        (challenge_data["msg_type"] == "system") & 
        (challenge_data["sys_event"].isin(["left", "joined", "added", "removed"]))
    ].copy()
    
    if system_events.empty:
        return pd.DataFrame(columns=["person", "event_type", "timestamp", "date", "hour", "multiple_events"])
    
    # Extract person names from system messages
    def extract_person_name(message: str, sys_event: str) -> str:
        """Extract person name from system message based on event type"""
        if pd.isna(message) or not isinstance(message, str):
            return "Unknown"
        
        # For left events: "Name יצא/ה" or "Name יצא/ה מהקבוצה"
        if sys_event == "left":
            # Remove the "יצא/ה" part and any trailing text
            name = message.replace("יצא/ה", "").strip()
            # Remove common suffixes
            name = name.replace("מהקבוצה", "").strip()
            # Keep the full identifier (phone number or name)
            name = name.strip(".,;:")
            return name if name else "Unknown"
        
        # For joined events: "Name הצטרף/ה לקבוצה"
        elif sys_event == "joined":
            name = message.replace("הצטרף/ה לקבוצה", "").strip()
            # Remove any additional text after the name
            if " באמצעות" in name:
                name = name.split(" באמצעות")[0].strip()
            name = name.strip(".,;:")
            return name if name else "Unknown"
        
        # For added events: "Admin צירף/ה את Name1, Name2, ..." or "Name צורפת על ידי Admin"
        elif sys_event == "added":
            if "צירף/ה את" in message or "צירפת את" in message:
                # Format: "Admin צירף/ה את Name1, Name2, Name3..." or "Admin צירפת את Name1, Name2, Name3..."
                # We want the person who was added (after "את"), not the admin (before "צירף/ה את")
                if "צירף/ה את" in message:
                    parts = message.split("צירף/ה את")
                else:
                    parts = message.split("צירפת את")
                    
                if len(parts) > 1:
                    # Get the part after "צירף/ה את" which contains the added people
                    added_people = parts[1].strip()
                    # Split by comma to get individual names, take the first one
                    first_person = added_people.split(",")[0].strip()
                    # Clean up any remaining artifacts but keep the full name
                    name = first_person.strip(".,;:")
                    return name
            elif "צורפת על ידי" in message:
                # This format means "Added by Admin" - the person who was added is not mentioned
                # This is not very interesting and happens only once, so we can ignore it
                return "Unknown"
            return "Unknown"
        
        # For removed events: "Admin הסיר/ה את Name"
        elif sys_event == "removed":
            if "הסיר/ה את" in message:
                parts = message.split("הסיר/ה את")
                if len(parts) > 1:
                    name = parts[1].strip().split(" ")[0]
                    name = name.strip(".,;:")
                    return name
            return "Unknown"
        
        return "Unknown"
    
    # Handle multiple people added in one event - create separate rows for each person
    expanded_events = []
    for _, row in system_events.iterrows():
        if row["sys_event"] == "added" and ("צירף/ה את" in row["message"] or "צירפת את" in row["message"]):
            # Extract all people who were added
            # Try both forms: "צירף/ה את" and "צירפת את"
            if "צירף/ה את" in row["message"]:
                parts = row["message"].split("צירף/ה את")
            else:
                parts = row["message"].split("צירפת את")
                
            if len(parts) > 1:
                added_people_text = parts[1].strip()
                # Split by comma and clean up each name
                people_names = []
                for person in added_people_text.split(","):
                    person = person.strip()
                    # Remove common suffixes and clean up
                    person = person.replace("ו", "").strip()  # Remove "and" (ו)
                    if person:
                        # Keep the full name but clean up artifacts
                        name = person.strip(".,;:")
                        if name and name != "":
                            people_names.append(name)
                
                # Create a row for each person added
                for person_name in people_names:
                    new_row = row.copy()
                    new_row["person"] = person_name
                    expanded_events.append(new_row)
            else:
                # Fallback to regular extraction
                person_name = extract_person_name(row["message"], row["sys_event"])
                new_row = row.copy()
                new_row["person"] = person_name
                expanded_events.append(new_row)
        else:
            # For non-added events, extract person name normally
            person_name = extract_person_name(row["message"], row["sys_event"])
            new_row = row.copy()
            new_row["person"] = person_name
            expanded_events.append(new_row)
    
    # Convert back to DataFrame
    if expanded_events:
        system_events = pd.DataFrame(expanded_events)
    else:
        system_events = pd.DataFrame(columns=system_events.columns)
    
    # Create the result DataFrame
    result = system_events[["person", "sys_event", "timestamp", "date", "hour"]].copy()
    result = result.rename(columns={"sys_event": "event_type"})
    
    # Map event types to more readable names
    event_type_mapping = {
        "left": "Left",
        "joined": "Joined", 
        "added": "Added",
        "removed": "Removed"
    }
    result["event_type"] = result["event_type"].map(event_type_mapping)
    
    # Check for multiple events per person
    person_event_counts = result.groupby("person").size()
    result["multiple_events"] = result["person"].map(person_event_counts) > 1
    
    # Sort by timestamp
    result = result.sort_values("timestamp").reset_index(drop=True)
    
    return result

def generate_report_text(report_data: Dict, challenge_name: str) -> str:
    """
    Generate a comprehensive text report for download.
    """
    report_lines = [
        f"COMPREHENSIVE GROUP REPORT",
        f"Challenge: {challenge_name}",
        f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 50,
        "",
        "CHALLENGE INFORMATION",
        "-" * 22,
        f"Challenge Name: {report_data['challenge_name']}",
        f"Group Color: {report_data['group_color']} {report_data['group_emoji']}",
        f"Challenge Period: {report_data['challenge_start_date']} - {report_data['challenge_end_date']}",
        f"Duration: {report_data['duration_days']} days",
        "",
        "LEADERSHIP TEAM",
        "-" * 16,
        f"Managers ({len(report_data['managers'])}): {', '.join(report_data['managers']) if report_data['managers'] else 'None'}",
        f"Guides ({len(report_data['guides'])}): {', '.join(report_data['guides']) if report_data['guides'] else 'None'}",
        "",
        "EXECUTIVE SUMMARY",
        "-" * 20,
        f"Total Messages: {report_data['total_messages']:,}",
        f"Active Participants: {report_data['active_participants']}",
        f"Average Messages per Day: {report_data['avg_messages_per_day']:.1f}",
        "",
        "PARTICIPATION BREAKDOWN",
        "-" * 25,
        f"Managers: {report_data['role_counts']['manager']} people, {report_data['role_messages']['manager']} messages",
        f"Guides: {report_data['role_counts']['guide']} people, {report_data['role_messages']['guide']} messages", 
        f"Participants: {report_data['role_counts']['participant']} people, {report_data['role_messages']['participant']} messages",
        "",
        "TOP CONTRIBUTORS",
        "-" * 18,
    ]
    
    if not report_data['top_contributors'].empty:
        for _, row in report_data['top_contributors'].head(10).iterrows():
            report_lines.append(f"{row['sender']} ({row['role']}): {row['messages']} messages")
    else:
        report_lines.append("No contributor data available")
    
    report_lines.extend([
        "",
        "GROUP DYNAMICS",
        "-" * 16,
        f"Members Who Left: {report_data['members_left']}",
        f"Peak Activity Hour: {report_data['peak_hour']}:00",
        "",
        "PARTICIPANT ENGAGEMENT",
        "-" * 25,
        f"Questions Asked: {report_data['questions_asked']}",
        "",
        "INSIGHTS & RECOMMENDATIONS",
        "-" * 28,
        f"• The group showed {'high' if report_data['avg_messages_per_day'] > 50 else 'moderate' if report_data['avg_messages_per_day'] > 20 else 'low'} activity levels",
        f"• Peak engagement occurred at {report_data['peak_hour']}:00",
        f"• {'Good' if report_data['members_left'] < 5 else 'Moderate' if report_data['members_left'] < 10 else 'High'} member retention rate",
    ])
    
    if report_data['role_counts']['manager'] > 0:
        manager_ratio = report_data['role_messages']['manager'] / max(report_data['total_messages'], 1)
        if manager_ratio > 0.3:
            report_lines.append("• Management shows high engagement in group discussions")
        elif manager_ratio > 0.1:
            report_lines.append("• Management maintains moderate presence in group discussions")
        else:
            report_lines.append("• Consider increasing management engagement in group discussions")
    
    report_lines.extend([
        "",
        "=" * 50,
        "End of Report"
    ])
    
    return "\n".join(report_lines)
