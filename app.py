
import streamlit as st
import pandas as pd
from parser import load_multiple
from roles import build_roles
from analysis import (
    apply_roles, members_who_left_events, members_who_left_unique,
    messages_per_group_per_challenge, unique_senders_per_group, total_messages_per_challenge,
    daily_activity, hourly_activity, hourly_activity_aggregated, average_over_challenges,
    get_challenge_date_bounds, filter_by_date_range, get_challenge_start_dates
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

# Tabs
tab_overview, tab_single, tab_compare, tab_avg = st.tabs(["Overview", "Single Challenge", "Compare challenges", "Average over selection"])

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
    selected_ch = st.selectbox("Pick a challenge", options=ch_ids, format_func=lambda i: f"{i} — {rdf[rdf['challenge_index']==i]['challenge'].iloc[0]}")
    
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
    
    c1, c2 = st.columns(2)
    with c1: 
        st.pyplot(plot_daily_activity(daily, challenge_index=selected_ch, title="Daily messages"))
    with c2: 
        st.pyplot(plot_hourly_aggregated(hourly_avg, challenge_index=selected_ch, title="Average Messages per Hour of Day"))

with tab_compare:
    st.subheader("Compare challenges")
    
    # Get challenge start dates for labeling
    challenge_dates = get_challenge_start_dates(rdf)
    
    colA, colB = st.columns(2)
    with colA:
        st.pyplot(plot_compare_metric(total, y_col="total_messages", title="Total messages (incl. system)", challenge_dates=challenge_dates))
        if "manager" in msgs.columns:
            tmp = msgs[["challenge_index","manager"]].rename(columns={"manager":"messages"})
            st.pyplot(plot_compare_metric(tmp, y_col="messages", title="Messages — managers", challenge_dates=challenge_dates))
        if "guide" in msgs.columns:
            tmp = msgs[["challenge_index","guide"]].rename(columns={"guide":"messages"})
            st.pyplot(plot_compare_metric(tmp, y_col="messages", title="Messages — guides", challenge_dates=challenge_dates))
        if "participant" in msgs.columns:
            tmp = msgs[["challenge_index","participant"]].rename(columns={"participant":"messages"})
            st.pyplot(plot_compare_metric(tmp, y_col="messages", title="Messages — participants", challenge_dates=challenge_dates))
    with colB:
        if "manager" in uniq.columns:
            tmp = uniq[["challenge_index","manager"]].rename(columns={"manager":"unique_senders"})
            st.pyplot(plot_compare_metric(tmp, y_col="unique_senders", title="Unique senders — managers", challenge_dates=challenge_dates))
        if "guide" in uniq.columns:
            tmp = uniq[["challenge_index","guide"]].rename(columns={"guide":"unique_senders"})
            st.pyplot(plot_compare_metric(tmp, y_col="unique_senders", title="Unique senders — guides", challenge_dates=challenge_dates))
        if "participant" in uniq.columns:
            tmp = uniq[["challenge_index","participant"]].rename(columns={"participant":"unique_senders"})
            st.pyplot(plot_compare_metric(tmp, y_col="unique_senders", title="Unique senders — participants", challenge_dates=challenge_dates))

with tab_avg:
    st.subheader("Average across selected challenges")
    ch_ids = sorted(rdf["challenge_index"].unique().tolist())
    selected = st.multiselect("Select challenges", options=ch_ids, default=ch_ids)
    if selected:
        avg_df = average_over_challenges(rdf, selected, restrict_roles=role_filter if role_filter else None, include_system=include_system)
        st.dataframe(avg_df, use_container_width=True)
        subset = rdf[rdf["challenge_index"].isin(selected)]
        hourly_avg = hourly_activity_aggregated(subset, restrict_roles=role_filter if role_filter else None, include_system=include_system)
        st.pyplot(plot_hourly_aggregated(hourly_avg, title="Hourly avg/day (selected)"))
