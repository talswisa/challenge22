
import streamlit as st
import pandas as pd
from parser import load_multiple
from roles import build_roles
from analysis import (
    apply_roles, members_who_left_events, members_who_left_unique,
    messages_per_group_per_challenge, unique_senders_per_group, total_messages_per_challenge,
    daily_activity, hourly_activity, hourly_activity_aggregated, average_over_challenges,
    get_challenge_date_bounds, filter_by_date_range, get_challenge_start_dates, get_challenge_colors,
    filter_by_colors, get_available_colors, get_color_display_names, filter_multiple_challenges_by_date_range,
    get_challenge_colors_with_shades, analyze_group_entry_exit_events
)
from visualization import (
    plot_daily_activity, plot_hourly_activity, plot_hourly_aggregated, plot_compare_metric
)

st.set_page_config(page_title="Challenge 22 WhatsApp Analyzer", layout="wide")

st.markdown(
    """
    <style>
    .metric-card {background: var(--background-color); border: 1px solid rgba(49,51,63,.2); padding: 12px; border-radius: 16px;}
    </style>
    """, unsafe_allow_html=True
)

st.title("Challenge 22 — WhatsApp Analyzer")

with st.sidebar:
    st.header("Load chats")
    uploaded = st.file_uploader("Upload WhatsApp chat .txt files", type=["txt"], accept_multiple_files=True)
    st.caption("Tip: you can drag multiple .txt files at once.")
    st.divider()
    st.header("Filters")
    role_filter = st.multiselect("Roles", options=["manager","guide","participant"], help="Limit charts/tables to selected roles")
    include_system = st.toggle("Include system events in counts", value=False, help="Counts join/leave/pin/etc. alongside messages")
    st.divider()
    st.header("Roles mapping")
    roles_file = st.file_uploader("Optional roles.csv (name,role)", type=["csv"])

if not uploaded:
    st.info("Upload at least one .txt export to begin.")
    st.stop()

paths = []
for up in uploaded:
    path = f"/tmp/{up.name}"
    with open(path, "wb") as f: f.write(up.getvalue())
    paths.append(path)

df = load_multiple(paths)

# Roles
existing_map = {}
if roles_file:
    roles_df = pd.read_csv(roles_file)
    for _, r in roles_df.iterrows():
        existing_map[str(r["name"])] = str(r["role"])
roles = build_roles(df, existing_map=existing_map)

# Editable roles table
people = sorted(set(df["sender"].dropna().tolist() + df["system_actor"].dropna().tolist()))
roles_table = pd.DataFrame({"name": people, "role": [roles.get(p, "participant") for p in people]})
st.subheader("Global roles")

# Configure column settings for the data editor
column_config = {
    "role": st.column_config.SelectboxColumn(
        "Role",
        help="Select the role for each person",
        options=["manager", "guide", "participant"],
        required=True,
    )
}

edited = st.data_editor(
    roles_table, 
    num_rows="dynamic", 
    use_container_width=True, 
    key="roles_editor",
    column_config=column_config,
    hide_index=True
)
roles = {row["name"]: row["role"] for _, row in edited.iterrows()}
st.download_button("Download roles.csv", data=edited.to_csv(index=False).encode("utf-8"), file_name="roles.csv")

rdf = apply_roles(df, roles)

# Color filter
if not rdf.empty:
    available_colors = get_available_colors(rdf)
    color_display_names = get_color_display_names()
    color_options = {color: color_display_names.get(color, color) for color in available_colors}
    selected_colors = st.sidebar.multiselect(
        "Challenge Colors", 
        options=list(color_options.keys()),
        format_func=lambda x: color_options[x],
        help="Filter to show only challenges with selected colors"
    )
    
    # Apply color filter
    rdf = filter_by_colors(rdf, selected_colors)
else:
    selected_colors = []

# Tabs
tab_overview, tab_single, tab_compare, tab_avg, tab_report = st.tabs(["Overview", "Single Challenge", "Compare challenges", "Average over selection", "Group Report"])

with tab_overview:
    st.subheader("Per-challenge metrics")
    msgs = messages_per_group_per_challenge(rdf, include_system=include_system)
    uniq = unique_senders_per_group(rdf)
    total = total_messages_per_challenge(rdf, include_system=True)
    left_e = members_who_left_events(rdf)
    left_u = members_who_left_unique(rdf)
    metrics = total.merge(left_e, on=["challenge_index","challenge"], how="left").merge(left_u, on=["challenge_index","challenge"], how="left")
    metrics = metrics.fillna(0).astype({"left_events":"int64","left_people_unique":"int64"})
    st.dataframe(metrics.sort_values("challenge_index"), use_container_width=True)

with tab_single:
    st.subheader("Single challenge explorer")
    ch_ids = sorted(rdf["challenge_index"].unique().tolist())
    # Get challenge dates for the selectbox
    challenge_dates_single = get_challenge_start_dates(rdf)
    selected_ch = st.selectbox("Pick a challenge", options=ch_ids, format_func=lambda i: challenge_dates_single.get(i, f"Challenge {i}"))
    
    # Get default date bounds for the selected challenge
    default_start, default_end = get_challenge_date_bounds(rdf, selected_ch)
    
    # Date range selectors
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input(
            "Start date",
            value=default_start.date() if default_start else None,
            help="Select the start date for analysis"
        )
    with col2:
        end_date = st.date_input(
            "End date", 
            value=default_end.date() if default_end else None,
            help="Select the end date for analysis"
        )
    
    # Apply date filtering
    data_for_analysis = rdf
    if start_date and end_date:
        from datetime import datetime
        start_datetime = datetime.combine(start_date, datetime.min.time())
        end_datetime = datetime.combine(end_date, datetime.min.time())
        data_for_analysis = filter_by_date_range(rdf, selected_ch, start_datetime, end_datetime)
    
    daily = daily_activity(data_for_analysis, restrict_roles=role_filter if role_filter else None, include_system=include_system)
    hourly_avg = hourly_activity_aggregated(data_for_analysis, restrict_roles=role_filter if role_filter else None, include_system=include_system)
    
    # Get challenge dates and colors for the selected challenge
    challenge_dates = get_challenge_start_dates(data_for_analysis)
    challenge_colors = get_challenge_colors_with_shades(data_for_analysis)
    
    c1, c2 = st.columns(2)
    with c1: 
        st.pyplot(plot_daily_activity(daily, challenge_index=selected_ch, title="Daily messages"))
    with c2: 
        st.pyplot(plot_hourly_aggregated(hourly_avg, challenge_index=selected_ch, title="Average Messages per Hour of Day",
                                        challenge_dates=challenge_dates, challenge_colors=challenge_colors))
    
    # Group entry/exit events table
    st.subheader("Group Entry/Exit Events")
    entry_exit_events = analyze_group_entry_exit_events(data_for_analysis, selected_ch)
    
    if not entry_exit_events.empty:
        # Format the table for better display
        display_events = entry_exit_events.copy()
        display_events["timestamp"] = pd.to_datetime(display_events["timestamp"]).dt.strftime("%d/%m/%Y %H:%M")
        display_events["date"] = pd.to_datetime(display_events["date"]).dt.strftime("%d/%m/%Y")
        display_events["hour"] = display_events["hour"].astype(str) + ":00"
        
        # Rename columns for better display
        display_events = display_events.rename(columns={
            "person": "Person",
            "event_type": "Event Type", 
            "timestamp": "Date & Time",
            "date": "Date",
            "hour": "Hour",
            "multiple_events": "Multiple Events"
        })
        
        # Style the table to highlight multiple events and work in dark mode
        def highlight_multiple_events(row):
            if row["Multiple Events"]:
                # Use a color that works in both light and dark mode
                return ['background-color: rgba(255, 107, 107, 0.2)'] * len(row)
            return [''] * len(row)
        
        styled_events = display_events.style.apply(highlight_multiple_events, axis=1)
        st.dataframe(styled_events, use_container_width=True, hide_index=True)
        
        # Summary statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            total_events = len(entry_exit_events)
            st.metric("Total Events", total_events)
        with col2:
            unique_people = entry_exit_events["person"].nunique()
            st.metric("Unique People", unique_people)
        with col3:
            multiple_events_count = entry_exit_events["multiple_events"].sum()
            st.metric("People with Multiple Events", multiple_events_count)
    else:
        st.info("No group entry/exit events found for this challenge.")

with tab_compare:
    st.subheader("Compare challenges")
    
    # Get challenge start dates and colors for labeling
    challenge_dates = get_challenge_start_dates(rdf)
    challenge_colors = get_challenge_colors(rdf)
    
    colA, colB = st.columns(2)
    with colA:
        st.pyplot(plot_compare_metric(total, y_col="total_messages", title="Total messages (incl. system)", challenge_dates=challenge_dates, challenge_colors=challenge_colors))
        if "manager" in msgs.columns:
            tmp = msgs[["challenge_index","manager"]].rename(columns={"manager":"messages"})
            st.pyplot(plot_compare_metric(tmp, y_col="messages", title="Messages — managers", challenge_dates=challenge_dates, challenge_colors=challenge_colors))
        if "guide" in msgs.columns:
            tmp = msgs[["challenge_index","guide"]].rename(columns={"guide":"messages"})
            st.pyplot(plot_compare_metric(tmp, y_col="messages", title="Messages — guides", challenge_dates=challenge_dates, challenge_colors=challenge_colors))
        if "participant" in msgs.columns:
            tmp = msgs[["challenge_index","participant"]].rename(columns={"participant":"messages"})
            st.pyplot(plot_compare_metric(tmp, y_col="messages", title="Messages — participants", challenge_dates=challenge_dates, challenge_colors=challenge_colors))
    with colB:
        if "manager" in uniq.columns:
            tmp = uniq[["challenge_index","manager"]].rename(columns={"manager":"unique_senders"})
            st.pyplot(plot_compare_metric(tmp, y_col="unique_senders", title="Unique senders — managers", challenge_dates=challenge_dates, challenge_colors=challenge_colors))
        if "guide" in uniq.columns:
            tmp = uniq[["challenge_index","guide"]].rename(columns={"guide":"unique_senders"})
            st.pyplot(plot_compare_metric(tmp, y_col="unique_senders", title="Unique senders — guides", challenge_dates=challenge_dates, challenge_colors=challenge_colors))
        if "participant" in uniq.columns:
            tmp = uniq[["challenge_index","participant"]].rename(columns={"participant":"unique_senders"})
            st.pyplot(plot_compare_metric(tmp, y_col="unique_senders", title="Unique senders — participants", challenge_dates=challenge_dates, challenge_colors=challenge_colors))

with tab_avg:
    st.subheader("Average across selected challenges")
    ch_ids = sorted(rdf["challenge_index"].unique().tolist())
    # Get challenge dates for the multiselect
    challenge_dates = get_challenge_start_dates(rdf)
    selected = st.multiselect("Select challenges", options=ch_ids, default=ch_ids, format_func=lambda i: challenge_dates.get(i, f"Challenge {i}"))
    if selected:
        # Apply 22-day date filtering to selected challenges (same logic as single challenge explorer)
        filtered_data = filter_multiple_challenges_by_date_range(rdf, selected)
        
        avg_df = average_over_challenges(filtered_data, selected, restrict_roles=role_filter if role_filter else None, include_system=include_system)
        st.dataframe(avg_df, use_container_width=True)
        
        subset = filtered_data[filtered_data["challenge_index"].isin(selected)]
        hourly_avg = hourly_activity_aggregated(subset, restrict_roles=role_filter if role_filter else None, include_system=include_system)
        
        # Get challenge dates and colors for the selected challenges
        challenge_dates = get_challenge_start_dates(filtered_data)
        challenge_colors = get_challenge_colors_with_shades(filtered_data)
        
        st.pyplot(plot_hourly_aggregated(hourly_avg, title="Hourly avg/day (selected) - 22-day challenge period", 
                                        challenge_dates=challenge_dates, challenge_colors=challenge_colors))

with tab_report:
    st.subheader("Comprehensive Group Report")
    
    # Challenge selection for report
    ch_ids = sorted(rdf["challenge_index"].unique().tolist())
    challenge_dates = get_challenge_start_dates(rdf)
    selected_ch_report = st.selectbox("Select challenge for report", options=ch_ids, format_func=lambda i: challenge_dates.get(i, f"Challenge {i}"), key="report_challenge")
    
    if selected_ch_report:
        from analysis import generate_comprehensive_report, generate_report_text
        from visualization import plot_report_summary, plot_participation_breakdown, plot_activity_timeline
        
        # Generate comprehensive report data
        report_data = generate_comprehensive_report(rdf, selected_ch_report, roles, include_system=include_system)
        
        # Report header
        challenge_name = rdf[rdf["challenge_index"] == selected_ch_report]["challenge"].iloc[0]
        st.markdown(f"## 📊 Report for: {challenge_name}")
        
        # Challenge information section
        st.subheader("📋 Challenge Information")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Challenge Name", report_data["challenge_name"])
        with col2:
            st.metric("Group Color", f"{report_data['group_color']} {report_data['group_emoji']}")
        with col3:
            st.metric("Start Date", report_data["challenge_start_date"])
        with col4:
            st.metric("End Date", report_data["challenge_end_date"])
        
        # Leadership team section
        st.subheader("👥 Leadership Team")
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Managers:**")
            if report_data["managers"]:
                for manager in report_data["managers"]:
                    st.write(f"• {manager}")
            else:
                st.write("• None")
        with col2:
            st.write("**Guides:**")
            if report_data["guides"]:
                for guide in report_data["guides"]:
                    st.write(f"• {guide}")
            else:
                st.write("• None")
        
        # Key metrics section
        st.subheader("📈 Key Metrics")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Messages", report_data["total_messages"])
        with col2:
            st.metric("Active Participants", report_data["active_participants"])
        with col3:
            st.metric("Challenge Duration", f"{report_data['duration_days']} days")
        with col4:
            st.metric("Avg Messages/Day", f"{report_data['avg_messages_per_day']:.1f}")
        
        # Summary visualization
        st.subheader("📈 Activity Summary")
        st.pyplot(plot_report_summary(report_data))
        
        # Participation breakdown
        st.subheader("👥 Participation Breakdown")
        col1, col2 = st.columns(2)
        with col1:
            st.pyplot(plot_participation_breakdown(report_data))
        with col2:
            # Participation metrics table
            participation_df = pd.DataFrame([
                {"Role": "Managers", "Count": report_data["role_counts"]["manager"], "Messages": report_data["role_messages"]["manager"]},
                {"Role": "Guides", "Count": report_data["role_counts"]["guide"], "Messages": report_data["role_messages"]["guide"]},
                {"Role": "Participants", "Count": report_data["role_counts"]["participant"], "Messages": report_data["role_messages"]["participant"]}
            ])
            st.dataframe(participation_df, use_container_width=True, hide_index=True)
        
        # Activity timeline
        st.subheader("⏰ Activity Timeline")
        st.pyplot(plot_activity_timeline(report_data))
        
        # Top contributors
        st.subheader("🏆 Top Contributors")
        top_contributors = report_data["top_contributors"]
        if not top_contributors.empty:
            st.dataframe(top_contributors, use_container_width=True, hide_index=True)
        else:
            st.info("No contributor data available")
        
        # Group dynamics
        st.subheader("🔄 Group Dynamics")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Members Who Left", report_data["members_left"])
        with col2:
            st.metric("Peak Activity Hour", f"{report_data['peak_hour']}:00")
        
        # Participant engagement analysis
        st.subheader("❓ Participant Engagement")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Questions Asked", report_data["questions_asked"])
        with col2:
            # Calculate engagement rate (questions per participant)
            if report_data["role_counts"]["participant"] > 0:
                engagement_rate = report_data["questions_asked"] / report_data["role_counts"]["participant"]
                st.metric("Questions per Participant", f"{engagement_rate:.1f}")
            else:
                st.metric("Questions per Participant", "N/A")
        
        # Download report
        st.subheader("📄 Download Report")
        report_text = generate_report_text(report_data, challenge_name)
        st.download_button(
            "Download Report as Text",
            data=report_text.encode("utf-8"),
            file_name=f"report_{challenge_name.replace(' ', '_')}.txt",
            mime="text/plain"
        )
