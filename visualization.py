
from typing import Optional
import pandas as pd
import matplotlib.pyplot as plt

def _prep_fig():
    fig = plt.figure(figsize=(6,3))
    ax = plt.gca()
    ax.grid(True, linestyle="--", alpha=0.3)
    return fig, ax

def plot_daily_activity(daily_df: pd.DataFrame, challenge_index: Optional[int] = None, title: Optional[str] = None):
    if challenge_index is not None:
        daily_df = daily_df[daily_df["challenge_index"] == challenge_index]
    if daily_df.empty:
        fig, ax = _prep_fig()
        ax.set_title("No data")
        return fig
    fig, ax = _prep_fig()
    for ch, sub in daily_df.groupby("challenge_index"):
        sub = sub.sort_values("date")
        # Convert dates to pandas datetime for proper plotting
        dates = pd.to_datetime(sub["date"])
        ax.plot(dates, sub["messages"], marker="o", label=f"Challenge {ch}")
    
    if title: ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Messages")
    
    # Format x-axis dates as dd.mm.yy and rotate
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d.%m.%y'))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, len(daily_df) // 10)))  # Adjust interval based on data size
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    ax.legend()
    fig.tight_layout()
    return fig

def plot_hourly_activity(hourly_df: pd.DataFrame, challenge_index: Optional[int] = None, title: Optional[str] = None):
    if challenge_index is not None:
        hourly_df = hourly_df[hourly_df["challenge_index"] == challenge_index]
    if hourly_df.empty:
        fig, ax = _prep_fig()
        ax.set_title("No data")
        return fig
    fig, ax = _prep_fig()
    for ch, sub in hourly_df.groupby("challenge_index"):
        sub = sub.sort_values("hour")
        ax.plot(sub["hour"], sub["messages"], marker="o", label=f"Challenge {ch}")
    if title: ax.set_title(title)
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Messages"); ax.set_xticks(range(0,24,1)); ax.legend()
    fig.tight_layout()
    return fig

def plot_hourly_aggregated(hourly_avg_df: pd.DataFrame, challenge_index: Optional[int] = None, title: Optional[str] = None):
    if challenge_index is not None:
        hourly_avg_df = hourly_avg_df[hourly_avg_df["challenge_index"] == challenge_index]
    if hourly_avg_df.empty:
        fig, ax = _prep_fig()
        ax.set_title("No data")
        return fig
    fig, ax = _prep_fig()
    for ch, sub in hourly_avg_df.groupby("challenge_index"):
        sub = sub.sort_values("hour")
        ax.plot(sub["hour"], sub["messages_per_day"], marker="o", label=f"Challenge {ch}")
    if title: ax.set_title(title)
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Avg messages per day"); ax.set_xticks(range(0,24,1)); ax.legend()
    fig.tight_layout()
    return fig

def plot_compare_metric(df: pd.DataFrame, y_col: str, title: Optional[str] = None, challenge_dates: Optional[dict] = None):
    if df.empty:
        fig, ax = _prep_fig()
        ax.set_title("No data")
        return fig
    fig, ax = _prep_fig()
    
    # Prepare x-axis labels
    if challenge_dates:
        # Use date labels if provided
        x_labels = [challenge_dates.get(idx, str(idx)) for idx in df["challenge_index"]]
        x_positions = range(len(df))
        ax.bar(x_positions, df[y_col])
        ax.set_xticks(x_positions)
        ax.set_xticklabels(x_labels, rotation=45, ha='right')
        ax.set_xlabel("Challenge start date")
    else:
        # Fallback to challenge index
        x = df["challenge_index"]
        y = df[y_col]
        ax.bar(x, y)
        ax.set_xlabel("Challenge index (oldest→newest)")
    
    if title: ax.set_title(title)
    ax.set_ylabel(y_col.replace("_"," ").title())
    fig.tight_layout()
    return fig
