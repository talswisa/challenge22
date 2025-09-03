
from typing import Optional
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# Configure matplotlib to use a font that supports emojis
def configure_emoji_font():
    """Configure matplotlib to use a font that supports emoji characters."""
    # For macOS, try to use system fonts that might support emojis
    # Set a fallback chain that includes fonts likely to support emojis
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = [
        'Apple Color Emoji',      # macOS emoji font
        'Helvetica Neue',         # macOS system font
        'Arial Unicode MS',       # Unicode font
        'Lucida Grande',          # macOS system font
        'DejaVu Sans'            # Fallback
    ]
    
    # Also try to set the font to handle Unicode properly
    plt.rcParams['axes.unicode_minus'] = False

# Configure the font when the module is imported
configure_emoji_font()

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
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Messages"); ax.set_xticks(range(0,24,1))
    fig.tight_layout()
    return fig

def plot_hourly_aggregated(hourly_avg_df: pd.DataFrame, challenge_index: Optional[int] = None, title: Optional[str] = None, challenge_dates: Optional[dict] = None, challenge_colors: Optional[dict] = None):
    if challenge_index is not None:
        hourly_avg_df = hourly_avg_df[hourly_avg_df["challenge_index"] == challenge_index]
    if hourly_avg_df.empty:
        fig, ax = _prep_fig()
        ax.set_title("No data")
        return fig
    fig, ax = _prep_fig()
    
    # Store data for calculating overall average
    all_hourly_data = []
    
    for ch, sub in hourly_avg_df.groupby("challenge_index"):
        sub = sub.sort_values("hour")
        
        # Get challenge label and color
        if challenge_dates and ch in challenge_dates:
            challenge_label = challenge_dates[ch]
        else:
            challenge_label = f"Challenge {ch}"
        
        challenge_color = challenge_colors.get(ch, None) if challenge_colors else None
        
        # Plot with appropriate color and label
        ax.plot(sub["hour"], sub["messages_per_day"], marker="o", 
                color=challenge_color, label=challenge_label)
        all_hourly_data.append(sub)
    
    # Calculate and plot overall average line if we have multiple challenges
    if len(all_hourly_data) > 1:
        # Create a complete hour grid (0-23)
        hours = list(range(24))
        overall_avg = []
        
        for hour in hours:
            hour_values = []
            for challenge_data in all_hourly_data:
                hour_row = challenge_data[challenge_data["hour"] == hour]
                if not hour_row.empty:
                    hour_values.append(hour_row["messages_per_day"].iloc[0])
            
            if hour_values:
                overall_avg.append(sum(hour_values) / len(hour_values))
            else:
                overall_avg.append(0)
        
        # Plot the overall average line
        ax.plot(hours, overall_avg, color='red', linewidth=2, linestyle='--', marker='s', markersize=4, label='Overall Average')
    
    if title: ax.set_title(title)
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Avg messages per day"); ax.set_xticks(range(0,24,1))
    fig.tight_layout()
    return fig

def plot_compare_metric(df: pd.DataFrame, y_col: str, title: Optional[str] = None, challenge_dates: Optional[dict] = None, challenge_colors: Optional[dict] = None):
    if df.empty:
        fig, ax = _prep_fig()
        ax.set_title("No data")
        return fig
    fig, ax = _prep_fig()
    
    # Ensure emoji font is set for this plot
    configure_emoji_font()
    
    # Prepare x-axis labels
    if challenge_dates:
        # Use date labels if provided
        x_labels = [challenge_dates.get(idx, str(idx)) for idx in df["challenge_index"]]
        x_positions = range(len(df))
        bars = ax.bar(x_positions, df[y_col])
        ax.set_xticks(x_positions)
        
        # Add value labels on top of each bar
        for i, (bar, value) in enumerate(zip(bars, df[y_col])):
            height = bar.get_height()
            if value == 0:
                # For zero values, place label above the bar
                ax.text(bar.get_x() + bar.get_width()/2., height + max(df[y_col]) * 0.01,
                       f'{int(value)}', ha='center', va='bottom', fontsize=9)
            else:
                # For non-zero values, place label inside the bar
                ax.text(bar.get_x() + bar.get_width()/2., height - max(df[y_col]) * 0.05,
                       f'{int(value)}', ha='center', va='top', fontsize=9)
        
        # Set colored labels if colors are provided
        if challenge_colors:
            labels = ax.get_xticklabels()
            for i, (label, challenge_idx) in enumerate(zip(labels, df["challenge_index"])):
                color = challenge_colors.get(challenge_idx, '#000000')
                label.set_color(color)
                label.set_text(x_labels[i])
            ax.set_xticklabels([label.get_text() for label in labels], rotation=45, ha='right')
        else:
            ax.set_xticklabels(x_labels, rotation=45, ha='right')
        
        ax.set_xlabel("Challenge start date")
    else:
        # Fallback to challenge index
        x = df["challenge_index"]
        y = df[y_col]
        bars = ax.bar(x, y)
        
        # Add value labels on top of each bar
        for bar, value in zip(bars, y):
            height = bar.get_height()
            if value == 0:
                # For zero values, place label above the bar
                ax.text(bar.get_x() + bar.get_width()/2., height + max(y) * 0.01,
                       f'{int(value)}', ha='center', va='bottom', fontsize=9)
            else:
                # For non-zero values, place label inside the bar
                ax.text(bar.get_x() + bar.get_width()/2., height - max(y) * 0.05,
                       f'{int(value)}', ha='center', va='top', fontsize=9)
        
        ax.set_xlabel("Challenge index (oldest→newest)")
    
    if title: ax.set_title(title)
    ax.set_ylabel(y_col.replace("_"," ").title())
    fig.tight_layout()
    return fig

def plot_report_summary(report_data: dict):
    """
    Create a summary visualization showing key metrics for the report.
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
    
    # Messages by role (pie chart)
    role_messages = report_data["role_messages"]
    labels = []
    sizes = []
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']  # Red, Teal, Blue
    
    for role, count in role_messages.items():
        if count > 0:
            labels.append(role.title())
            sizes.append(count)
    
    if sizes:
        ax1.pie(sizes, labels=labels, colors=colors[:len(sizes)], autopct='%1.1f%%', startangle=90)
        ax1.set_title("Messages by Role")
    else:
        ax1.text(0.5, 0.5, "No data", ha='center', va='center', transform=ax1.transAxes)
        ax1.set_title("Messages by Role")
    
    # Daily activity trend
    daily_data = report_data["daily_activity"]
    if not daily_data.empty:
        ax2.plot(daily_data["date"], daily_data["messages"], marker='o', linewidth=2, markersize=4)
        ax2.set_title("Daily Activity Trend")
        ax2.set_xlabel("Date")
        ax2.set_ylabel("Messages")
        ax2.grid(True, alpha=0.3)
        
        # Format x-axis dates
        import matplotlib.dates as mdates
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m'))
        ax2.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, len(daily_data) // 8)))
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
    else:
        ax2.text(0.5, 0.5, "No data", ha='center', va='center', transform=ax2.transAxes)
        ax2.set_title("Daily Activity Trend")
    
    # Hourly activity pattern
    hourly_data = report_data["hourly_activity"]
    if not hourly_data.empty:
        # Create full 24-hour grid
        hours = list(range(24))
        hourly_counts = [0] * 24
        for _, row in hourly_data.iterrows():
            hourly_counts[row["hour"]] = row["messages"]
        
        ax3.bar(hours, hourly_counts, color='#45B7D1', alpha=0.7)
        ax3.set_title("Hourly Activity Pattern")
        ax3.set_xlabel("Hour of Day")
        ax3.set_ylabel("Messages")
        ax3.set_xticks(range(0, 24, 2))
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, "No data", ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title("Hourly Activity Pattern")
    
    # Key metrics bar chart
    metrics = ["Total\nMessages", "Active\nParticipants", "Duration\n(Days)", "Avg/Day"]
    values = [
        report_data["total_messages"],
        report_data["active_participants"], 
        report_data["duration_days"],
        round(report_data["avg_messages_per_day"], 1)
    ]
    
    bars = ax4.bar(metrics, values, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
    ax4.set_title("Key Metrics")
    ax4.set_ylabel("Count")
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + max(values) * 0.01,
                f'{value}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    return fig

def plot_participation_breakdown(report_data: dict):
    """
    Create a detailed participation breakdown visualization.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Role distribution (people count)
    role_counts = report_data["role_counts"]
    roles = list(role_counts.keys())
    counts = list(role_counts.values())
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    bars1 = ax1.bar(roles, counts, color=colors)
    ax1.set_title("People by Role")
    ax1.set_ylabel("Number of People")
    
    # Add value labels
    for bar, count in zip(bars1, counts):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + max(counts) * 0.01,
                f'{count}', ha='center', va='bottom', fontweight='bold')
    
    # Messages by role
    role_messages = report_data["role_messages"]
    msg_counts = [role_messages[role] for role in roles]
    
    bars2 = ax2.bar(roles, msg_counts, color=colors)
    ax2.set_title("Messages by Role")
    ax2.set_ylabel("Number of Messages")
    
    # Add value labels
    for bar, count in zip(bars2, msg_counts):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + max(msg_counts) * 0.01,
                f'{count}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    return fig

def plot_activity_timeline(report_data: dict):
    """
    Create an activity timeline showing daily patterns and key events.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    daily_data = report_data["daily_activity"]
    if not daily_data.empty:
        # Plot daily activity
        ax.plot(daily_data["date"], daily_data["messages"], marker='o', linewidth=2, markersize=6, color='#45B7D1')
        
        # Add average line
        avg_messages = daily_data["messages"].mean()
        ax.axhline(y=avg_messages, color='red', linestyle='--', alpha=0.7, label=f'Average: {avg_messages:.1f}')
        
        # Highlight peak day
        peak_day = daily_data.loc[daily_data["messages"].idxmax()]
        ax.scatter(peak_day["date"], peak_day["messages"], color='red', s=100, zorder=5, label=f'Peak: {peak_day["messages"]} messages')
        
        ax.set_title("Activity Timeline")
        ax.set_xlabel("Date")
        ax.set_ylabel("Messages per Day")
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Format x-axis dates
        import matplotlib.dates as mdates
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m'))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, len(daily_data) // 8)))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # Add annotations for key metrics
        total_days = len(daily_data)
        total_messages = daily_data["messages"].sum()
        ax.text(0.02, 0.98, f'Total Days: {total_days}\nTotal Messages: {total_messages}', 
                transform=ax.transAxes, verticalalignment='top', 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    else:
        ax.text(0.5, 0.5, "No activity data available", ha='center', va='center', transform=ax.transAxes)
        ax.set_title("Activity Timeline")
    
    plt.tight_layout()
    return fig
