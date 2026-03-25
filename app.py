# ============================================================
# CNC TOOL REMAINING USEFUL LIFE — PHASE 4: LIVE DASHBOARD
# ============================================================
# HOW TO DEPLOY (no coding needed):
#
#   STEP 1 — Create a free GitHub account at github.com
#   STEP 2 — Create a new repository called "cnc-tool-dashboard"
#   STEP 3 — Upload THIS file (rename it to app.py) + requirements.txt
#   STEP 4 — Go to share.streamlit.io → Connect GitHub → Deploy
#   STEP 5 — Your dashboard will have a public URL you can share
#             with your maintenance team on any device
#
# REQUIREMENTS FILE — create a file named requirements.txt with:
#   streamlit
#   torch
#   pandas
#   scikit-learn
#   openpyxl
#   plotly
#   numpy
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import pickle
import json
import torch
import torch.nn as nn
from datetime import datetime, timedelta
import smtplib
from email.mime.text import MIMEText
import os

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="CNC Tool Life Monitor",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #f8f9fa;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        border: 1px solid #e0e0e0;
    }
    .red-card    { background: #fff0f0; border-color: #ff4444; }
    .yellow-card { background: #fffbe6; border-color: #ffcc00; }
    .green-card  { background: #f0fff4; border-color: #00cc66; }
    .big-number  { font-size: 2.2rem; font-weight: 700; }
    .red-num     { color: #cc0000; }
    .yellow-num  { color: #cc8800; }
    .green-num   { color: #006633; }
    .card-label  { font-size: 0.85rem; color: #666; margin-top: 4px; }
    div[data-testid="stMetricValue"] { font-size: 1.8rem; }
</style>
""", unsafe_allow_html=True)

# ── Model definition (must match Phase 3 exactly) ───────────
class CNCToolRULModel(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze()

# ── Load model + scalers ─────────────────────────────────────
@st.cache_resource
def load_model_assets():
    """Load model, scalers and config from uploaded files."""
    try:
        with open("model_config.json") as f:
            config = json.load(f)
        with open("scaler_X.pkl", "rb") as f:
            scaler_X = pickle.load(f)
        with open("scaler_y.pkl", "rb") as f:
            scaler_y = pickle.load(f)
        model = CNCToolRULModel(input_size=config["input_size"])
        model.load_state_dict(torch.load("cnc_rul_model.pth", map_location="cpu"))
        model.eval()
        return model, scaler_X, scaler_y, config
    except FileNotFoundError:
        return None, None, None, None

# ── Prediction helper ─────────────────────────────────────────
def predict_rul(model, scaler_X, scaler_y, config, oem_max, hours_run,
                cutting_speed=300, tool_code=0, material_code=0):
    pct    = hours_run / oem_max if oem_max > 0 else 0
    feats  = [oem_max, hours_run, pct, pct, cutting_speed, tool_code, material_code]
    x      = np.array([feats], dtype=np.float32)
    x_sc   = scaler_X.transform(x)
    with torch.no_grad():
        pred_sc = model(torch.tensor(x_sc)).numpy()
    rul = float(scaler_y.inverse_transform(pred_sc.reshape(-1,1))[0][0])
    return max(0.0, rul)

# ── Status helper ─────────────────────────────────────────────
def get_status(pct_remaining):
    if pct_remaining <= 10:
        return "🔴 CRITICAL",  "red",    "#cc0000"
    elif pct_remaining <= 20:
        return "🟡 WARNING",   "yellow", "#cc8800"
    else:
        return "🟢 OK",        "green",  "#006633"

# ── Email alert ───────────────────────────────────────────────
def send_email_alert(to_email, tool_id, rul_hours, pct_remaining,
                     from_email, app_password):
    """Send Gmail alert. Requires Gmail App Password (not regular password)."""
    status_text = "CRITICAL — Change immediately" if pct_remaining <= 10 else "WARNING — Plan change soon"
    body = f"""
CNC Tool Life Alert — {datetime.now().strftime('%d %b %Y %H:%M')}

Tool ID       : {tool_id}
Status        : {status_text}
RUL Remaining : {rul_hours:.1f} hours
Life Remaining: {pct_remaining:.1f}%

Please arrange tool change before the next production run.

— CNC Tool Life Monitor
    """
    msg            = MIMEText(body)
    msg["Subject"] = f"[CNC Alert] Tool {tool_id} — {status_text}"
    msg["From"]    = from_email
    msg["To"]      = to_email
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(from_email, app_password)
            server.sendmail(from_email, to_email, msg.as_string())
        return True
    except Exception as e:
        return str(e)

# ════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/cnc-machine.png", width=72)
    st.title("CNC Tool Monitor")
    st.markdown("---")

    st.subheader("📂 Upload Model Files")
    st.caption("Upload the 4 files saved from Phase 3 (Google Drive → CNC_Tool_Model folder)")

    col1, col2 = st.columns(2)
    with col1:
        f_model  = st.file_uploader("cnc_rul_model.pth",   type="pth")
        f_scaler_x = st.file_uploader("scaler_X.pkl",       type="pkl")
    with col2:
        f_config = st.file_uploader("model_config.json",   type="json")
        f_scaler_y = st.file_uploader("scaler_y.pkl",       type="pkl")

    # Save uploaded files locally so load_model_assets() can find them
    for fname, fobj in [
        ("cnc_rul_model.pth",  f_model),
        ("scaler_X.pkl",       f_scaler_x),
        ("scaler_y.pkl",       f_scaler_y),
        ("model_config.json",  f_config),
    ]:
        if fobj:
            with open(fname, "wb") as out:
                out.write(fobj.read())

    model_ready = all([f_model, f_scaler_x, f_scaler_y, f_config])

    st.markdown("---")
    st.subheader("⚙️ Alert Settings")
    alert_email   = st.text_input("Alert email address", placeholder="maintenance@yourcompany.com")
    from_email    = st.text_input("Your Gmail address",   placeholder="yourname@gmail.com")
    app_password  = st.text_input("Gmail App Password",   type="password",
                                   help="Get this from Google Account → Security → App Passwords")
    warn_threshold  = st.slider("Warning level (%)",  10, 40, 20)
    crit_threshold  = st.slider("Critical level (%)",  5, 20, 10)

    st.markdown("---")
    st.caption("📖 [How to get Gmail App Password](https://support.google.com/accounts/answer/185833)")

# ════════════════════════════════════════════════════════════
# MAIN DASHBOARD
# ════════════════════════════════════════════════════════════
st.title("🔧 CNC Tool Remaining Life Monitor")
st.caption(f"Last updated: {datetime.now().strftime('%d %b %Y  %H:%M')}")

if not model_ready:
    st.info("👈 Upload your 4 model files in the sidebar to activate predictions.", icon="ℹ️")
    st.markdown("""
    **How to get your model files:**
    1. Complete Phase 3 (Google Colab training notebook)
    2. Open Google Drive → CNC_Tool_Model folder
    3. Download all 4 files to your computer
    4. Upload them using the sidebar on the left

    **New here?** Start with Phase 3 to train your model first.
    """)
    st.stop()

model, scaler_X, scaler_y, config = load_model_assets()

if model is None:
    st.error("❌ Could not load model files. Please re-upload all 4 files.")
    st.stop()

st.success(f"✅ Model loaded  |  Accuracy: ±{config.get('mae_hours', '?')} hours (MAE)  |  MAPE: {config.get('mape_pct', '?')}%")

# ── TABS ─────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Live Tool Status",
    "🔮 Predict RUL",
    "📈 Trend Analysis",
    "📋 Tool Log"
])

# ════════════════════════════════════════════════════════════
# TAB 1 — Live Tool Status
# ════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Current Tool Status — Enter Today's Running Hours")
    st.caption("Fill in the current hours for each active tool. Dashboard updates instantly.")

    # Session state to persist tool entries
    if "tools" not in st.session_state:
        st.session_state.tools = [
            {"tool_id": "TOOL-001", "tool_type": "Carbide End Mill 10mm",
             "machine": "CNC-01", "oem_max": 200.0, "hours_run": 0.0, "speed": 350.0},
        ]

    # Add / remove tool buttons
    col_add, col_clear, _ = st.columns([1, 1, 5])
    with col_add:
        if st.button("➕ Add tool"):
            st.session_state.tools.append(
                {"tool_id": f"TOOL-{len(st.session_state.tools)+1:03d}",
                 "tool_type": "", "machine": "CNC-01",
                 "oem_max": 200.0, "hours_run": 0.0, "speed": 300.0}
            )
    with col_clear:
        if st.button("🗑️ Clear all"):
            st.session_state.tools = []

    results = []
    for i, tool in enumerate(st.session_state.tools):
        with st.expander(f"🔩 {tool['tool_id']}  —  {tool['machine']}", expanded=True):
            c1, c2, c3, c4, c5 = st.columns([2, 2, 1.5, 1.5, 1.5])
            tool["tool_id"]   = c1.text_input("Tool ID",         tool["tool_id"],   key=f"id_{i}")
            tool["machine"]   = c2.text_input("Machine ID",      tool["machine"],   key=f"mc_{i}")
            tool["oem_max"]   = c3.number_input("OEM Max (hrs)", tool["oem_max"],   min_value=1.0, key=f"oem_{i}")
            tool["hours_run"] = c4.number_input("Hours Run",     tool["hours_run"], min_value=0.0,
                                                max_value=float(tool["oem_max"]) * 1.5, key=f"hr_{i}")
            tool["speed"]     = c5.number_input("Speed (m/min)", tool["speed"],     min_value=0.0, key=f"sp_{i}")

            rul     = predict_rul(model, scaler_X, scaler_y, config,
                                  tool["oem_max"], tool["hours_run"], tool["speed"])
            pct_rem = rul / tool["oem_max"] * 100
            status_label, status_color, hex_color = get_status(pct_rem)

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Predicted RUL",     f"{rul:.1f} hrs")
            r2.metric("Life Remaining",    f"{pct_rem:.1f}%")
            r3.metric("Hours Run",         f"{tool['hours_run']:.1f} hrs")
            r4.metric("Status",            status_label)

            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode  = "gauge+number",
                value = pct_rem,
                number = {"suffix": "% left", "font": {"size": 28}},
                gauge = {
                    "axis": {"range": [0, 100]},
                    "bar":  {"color": hex_color},
                    "steps": [
                        {"range": [0,  10], "color": "#ffe0e0"},
                        {"range": [10, 20], "color": "#fff8e0"},
                        {"range": [20, 100],"color": "#e0f7e9"},
                    ],
                    "threshold": {
                        "line":  {"color": "red", "width": 3},
                        "thickness": 0.8,
                        "value": crit_threshold
                    }
                },
                title = {"text": f"{tool['tool_id']} — {tool['machine']}"}
            ))
            fig.update_layout(height=240, margin=dict(t=40, b=20, l=20, r=20))
            st.plotly_chart(fig, use_container_width=True, key=f"gauge_{i}")

            # Auto-alert
            if pct_rem <= crit_threshold and alert_email and from_email and app_password:
                if st.button(f"📧 Send critical alert for {tool['tool_id']}", key=f"alert_{i}"):
                    result = send_email_alert(alert_email, tool["tool_id"],
                                              rul, pct_rem, from_email, app_password)
                    if result is True:
                        st.success("✅ Alert email sent!")
                    else:
                        st.error(f"❌ Email failed: {result}")

            results.append({
                "Tool ID":       tool["tool_id"],
                "Machine":       tool["machine"],
                "Hours Run":     tool["hours_run"],
                "OEM Max (hrs)": tool["oem_max"],
                "RUL (hrs)":     round(rul, 1),
                "Life Left %":   round(pct_rem, 1),
                "Status":        status_label,
            })

    # Summary table
    if results:
        st.markdown("---")
        st.subheader("Summary Table")
        result_df = pd.DataFrame(results)
        st.dataframe(result_df, use_container_width=True, hide_index=True)

        csv = result_df.to_csv(index=False)
        st.download_button("⬇️ Download summary CSV", csv,
                           f"tool_status_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                           "text/csv")

# ════════════════════════════════════════════════════════════
# TAB 2 — Single Prediction
# ════════════════════════════════════════════════════════════
with tab2:
    st.subheader("🔮 Predict Remaining Life for One Tool")
    st.caption("Enter tool parameters below and click Predict.")

    p1, p2 = st.columns(2)
    with p1:
        p_tool_id  = st.text_input("Tool ID / Tag",        "TOOL-NEW")
        p_oem_max  = st.number_input("OEM Max Life (hrs)", min_value=1.0, value=200.0, step=10.0)
        p_hrs      = st.number_input("Actual Hours Run",   min_value=0.0, value=100.0, step=5.0,
                                     max_value=float(p_oem_max) * 1.5)
    with p2:
        p_machine  = st.text_input("Machine ID",           "CNC-01")
        p_speed    = st.number_input("Cutting Speed (m/min)", min_value=0.0, value=300.0, step=10.0)
        p_material = st.text_input("Workpiece Material",   "SS304")

    if st.button("🔮 Predict RUL", type="primary", use_container_width=True):
        rul     = predict_rul(model, scaler_X, scaler_y, config, p_oem_max, p_hrs, p_speed)
        pct_rem = rul / p_oem_max * 100
        sl, sc, hx = get_status(pct_rem)

        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted RUL",  f"{rul:.1f} hours")
        c2.metric("Life Remaining", f"{pct_rem:.1f}%")
        c3.metric("Status",         sl)

        # Visual life bar
        st.markdown(f"""
        <div style="margin:12px 0 4px;font-size:0.85rem;color:#666">Life consumed</div>
        <div style="background:#eee;border-radius:8px;height:28px;overflow:hidden">
          <div style="background:{hx};width:{min(p_hrs/p_oem_max*100,100):.1f}%;
                      height:100%;border-radius:8px;transition:width 0.5s"></div>
        </div>
        <div style="display:flex;justify-content:space-between;font-size:0.8rem;margin-top:4px">
          <span>0 hrs</span><span>{p_hrs:.0f} hrs used</span><span>{p_oem_max:.0f} hrs max</span>
        </div>
        """, unsafe_allow_html=True)

        if pct_rem <= crit_threshold:
            st.error(f"🔴 CRITICAL: Only {rul:.1f} hours left. Change this tool before the next run!")
        elif pct_rem <= warn_threshold:
            st.warning(f"🟡 WARNING: {rul:.1f} hours left. Plan tool change at the next stop.")
        else:
            st.success(f"🟢 OK: {rul:.1f} hours remaining. Tool is within safe operating range.")

# ════════════════════════════════════════════════════════════
# TAB 3 — Trend Analysis
# ════════════════════════════════════════════════════════════
with tab3:
    st.subheader("📈 Tool Wear Trend — Simulate Future RUL")
    st.caption("See how a tool's remaining life drops over time as hours accumulate.")

    t1, t2, t3 = st.columns(3)
    trend_oem   = t1.number_input("OEM Max Life (hrs)", 1.0,  500.0, 200.0, key="t_oem")
    trend_start = t2.number_input("Current Hours Run",  0.0,  float(trend_oem), 50.0, key="t_start")
    trend_rate  = t3.number_input("Usage Rate (hrs/day)",0.1, 24.0,  8.0,  key="t_rate")

    hours_range = np.arange(trend_start, trend_oem * 1.05, max(1, trend_oem / 50))
    rul_values  = [predict_rul(model, scaler_X, scaler_y, config, trend_oem, h) for h in hours_range]
    days_range  = (hours_range - trend_start) / trend_rate

    # Find warning and critical crossings
    warn_day = crit_day = None
    for d, r, h in zip(days_range, rul_values, hours_range):
        p = r / trend_oem * 100
        if warn_day is None and p <= warn_threshold:
            warn_day = d
        if crit_day is None and p <= crit_threshold:
            crit_day = d

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=days_range, y=rul_values,
        mode="lines", name="Predicted RUL",
        line=dict(color="#2E75B6", width=2.5)
    ))
    fig2.add_hline(y=trend_oem * warn_threshold / 100, line_dash="dot",
                   line_color="orange", annotation_text=f"⚠ Warning ({warn_threshold}%)")
    fig2.add_hline(y=trend_oem * crit_threshold / 100, line_dash="dot",
                   line_color="red",    annotation_text=f"🔴 Critical ({crit_threshold}%)")
    fig2.update_layout(
        title="RUL Projection (hours remaining vs days from now)",
        xaxis_title="Days from today",
        yaxis_title="Predicted RUL (hours)",
        height=380,
        legend=dict(orientation="h", y=1.02)
    )
    st.plotly_chart(fig2, use_container_width=True)

    if warn_day is not None:
        warn_date = datetime.now() + timedelta(days=float(warn_day))
        st.info(f"🟡 Warning level reached in **{warn_day:.0f} days** (around {warn_date.strftime('%d %b %Y')})")
    if crit_day is not None:
        crit_date = datetime.now() + timedelta(days=float(crit_day))
        st.error(f"🔴 Critical level reached in **{crit_day:.0f} days** (around {crit_date.strftime('%d %b %Y')})")

# ════════════════════════════════════════════════════════════
# TAB 4 — Tool Log Upload
# ════════════════════════════════════════════════════════════
with tab4:
    st.subheader("📋 Upload Tool Change Log")
    st.caption("Upload your Excel tracker to see historical performance and model accuracy.")

    uploaded_log = st.file_uploader("Upload CNC_Tool_Life_Tracker.xlsx", type=["xlsx", "csv"])
    if uploaded_log:
        try:
            if uploaded_log.name.endswith(".csv"):
                log_df = pd.read_csv(uploaded_log)
            else:
                log_df = pd.read_excel(uploaded_log, sheet_name="Tool Change Log", header=2)

            log_df.columns = [str(c).strip() for c in log_df.columns]
            col_map = {
                'Date of Change':        'date',
                'Machine ID':            'machine_id',
                'Tool Type':             'tool_type',
                'OEM Max Life (hrs)':    'oem_max_life',
                'Actual Hours Run':      'hours_run',
                'Reason for Change':     'reason',
            }
            log_df.rename(columns=col_map, inplace=True)
            log_df.dropna(subset=['oem_max_life', 'hours_run'], inplace=True)
            log_df['oem_max_life'] = pd.to_numeric(log_df['oem_max_life'], errors='coerce')
            log_df['hours_run']    = pd.to_numeric(log_df['hours_run'],    errors='coerce')
            log_df.dropna(subset=['oem_max_life', 'hours_run'], inplace=True)
            log_df['pct_life_used'] = log_df['hours_run'] / log_df['oem_max_life'] * 100

            st.success(f"✅ Loaded {len(log_df)} tool change records")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total changes logged", len(log_df))
            m2.metric("Avg life used at change", f"{log_df['pct_life_used'].mean():.1f}%")
            m3.metric("Broken tools", len(log_df[log_df.get('reason','') == 'Broken']) if 'reason' in log_df else "—")
            m4.metric("Machines tracked", log_df['machine_id'].nunique() if 'machine_id' in log_df else "—")

            # Reason breakdown
            if 'reason' in log_df.columns:
                reason_counts = log_df['reason'].value_counts().reset_index()
                reason_counts.columns = ['Reason', 'Count']
                fig3 = px.pie(reason_counts, names='Reason', values='Count',
                              title="Tool Change Reasons",
                              color_discrete_sequence=px.colors.qualitative.Set2)
                fig3.update_layout(height=320)
                st.plotly_chart(fig3, use_container_width=True)

            # Avg life used by tool type
            if 'tool_type' in log_df.columns:
                tool_summary = (log_df.groupby('tool_type')['pct_life_used']
                                .agg(['mean', 'min', 'max', 'count'])
                                .round(1).reset_index())
                tool_summary.columns = ['Tool Type', 'Avg % Used', 'Min %', 'Max %', 'Count']
                st.subheader("Life Used by Tool Type")
                st.dataframe(tool_summary, use_container_width=True, hide_index=True)

            st.subheader("Full Log")
            st.dataframe(log_df, use_container_width=True, hide_index=True)

        except Exception as e:
            st.error(f"Could not read file: {e}")
            st.caption("Make sure you upload the correct CNC_Tool_Life_Tracker.xlsx file from Phase 1.")

# ── Footer ────────────────────────────────────────────────────
st.markdown("---")
st.caption("CNC Tool Life Monitor · Built with PyTorch + Streamlit · Phase 4 of CNC Predictive Maintenance")
