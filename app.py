import os
import time
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import serial
import streamlit as st
from train import MODEL_FILE, PolyRidgeModel, train_and_save  # noqa: F401

st.set_page_config(page_title="AeroFocus AI", layout="wide")


@st.cache_resource
def load_bundle():
    if not os.path.exists(MODEL_FILE):
        train_and_save()
    return joblib.load(MODEL_FILE)


bundle = load_bundle()
time_model = bundle["model"]
focus_model = bundle.get("focus_model")


def init_state():
    defaults = {
        "history": pd.DataFrame(columns=["sim_min", "co2_no_ai", "co2_with_ai", "pred_sec", "vent_open"]),
        "vent_events": [],
        "co2_no_ai": 430.0,
        "co2_with_ai": 430.0,
        "ai_vent_open": False,
        "step_count": 0,
        "vent_open_ticks": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()


def reset_simulation():
    st.session_state.history = st.session_state.history.iloc[0:0]
    st.session_state.vent_events = []
    st.session_state.co2_no_ai = 430.0
    st.session_state.co2_with_ai = 430.0
    st.session_state.ai_vent_open = False
    st.session_state.step_count = 0
    st.session_state.vent_open_ticks = 0


st.title("AeroFocus AI - Predictive Indoor CO2 & Automated Ventilation System")
st.caption(
    f"Trajectory Model (Polynomial Ridge): R2 = {bundle.get('r2', 0.99):.3f}, MAE = {bundle.get('mae', 5.0):.1f}s | "
    f"Cognitive Focus Model (Random Forest): R2 = {bundle.get('focus_r2', 0.90):.3f}, "
    f"MAE = {bundle.get('focus_mae', 2.0):.1f}%"
)

# Default values initialized across all modes
num_students = 65
room_vol_m3 = 150
exhale_lps = 0.005
vent_airflow_lps = 950.0
lead_time_sec = 105
auto_vent = True
manual_window = False
com_port = "COM4"
sync_hardware = True
sidebar_telemetry_slot = None

with st.sidebar:
    st.header("1. Exhibition Mode")
    mode = st.radio(
        "Select Mode",
        [
            "Class Battle: Without ML vs. With AI",
            "Interactive Classroom Digital Twin",
            "Live Arduino Serial",
        ],
        on_change=reset_simulation,
    )
    st.divider()

    if mode == "Class Battle: Without ML vs. With AI":
        st.subheader("Locked Benchmark Setup")
        st.info(
            "**Scenario:** 65 Students in a closed 150 m3 AC classroom.\n\n"
            "- **Red Dotted Line:** Standard room (window only opens late at 1,550 ppm).\n"
            "- **Blue Solid Line:** AeroFocus AI predicts buildup rate and opens cross-ventilation near 1,000 ppm."
        )
        lead_time_sec = 105

    elif mode == "Interactive Classroom Digital Twin":
        st.subheader("2. Judge 'What-If' Controls")
        num_students = st.slider("Students in Classroom", 10, 90, 55, step=5)
        room_vol_m3 = st.slider("Classroom Volume (m3)", 80, 300, 150, step=10)
        activity = st.selectbox(
            "Student Activity Level",
            [
                "Quiet Exam / Lecture (0.005 L/s)",
                "Group Discussion (0.007 L/s)",
                "Light / Resting (0.004 L/s)",
            ],
        )
        exhale_lps = 0.007 if "Group" in activity else (0.004 if "Light" in activity else 0.005)
        vent_airflow_lps = float(st.slider("Window / Exhaust Airflow (L/s)", 200, 1200, 950, step=50))
        lead_time_sec = st.slider("AI Early-Trigger Lead Time (sec)", 60, 360, 105, step=15)

        st.divider()
        st.subheader("3. Actuator Control")
        auto_vent = st.toggle("Enable AI Auto-Ventilation", value=True)
        if not auto_vent:
            manual_window = st.toggle("Manual Window Override (Human)", value=False)

    else:
        st.subheader("Live Sensor Config")
        lead_time_sec = st.slider("AI Early-Trigger Lead Time (sec)", 60, 300, 180, step=15)
        auto_vent = st.toggle("Enable AI Auto-Ventilation", value=True)
        sidebar_telemetry_slot = st.empty()

    st.divider()
    st.subheader("Hardware Actuator Sync")
    com_port = st.text_input("Arduino COM Port", value="COM4")
    sync_hardware = st.toggle("Drive Physical Servos & 12V Fan", value=True)
    hw_status_slot = st.empty()

    st.divider()
    if st.button("Reset & Restart Demo", use_container_width=True):
        reset_simulation()
        st.rerun()


def predict_cognitive_focus(co2_ppm: float, temp_c: float, humidity: float) -> int:
    """Predicts student cognitive focus using the trained Random Forest model."""
    if focus_model is not None:
        X_focus = pd.DataFrame(
            [[co2_ppm, temp_c, humidity]],
            columns=bundle.get("focus_features", ["co2_ppm", "temp_c", "humidity"]),
        )
        pred_focus = float(focus_model.predict(X_focus)[0])
        return int(np.clip(round(pred_focus), 35, 100))

    if co2_ppm <= 600:
        return 100
    drop = ((co2_ppm - 600.0) / 800.0) * 35.0
    return int(np.clip(round(100.0 - drop), 45, 100))


def step_physics(current_co2: float, students: int, vol_m3: int, exhale: float, vent_open: bool, vent_power: float):
    room_vol_liters = vol_m3 * 1000.0
    gen = (students * exhale * 1e6) / room_vol_liters
    airflow = vent_power if vent_open else 6.0
    rem = (airflow / room_vol_liters) * (current_co2 - 420.0)
    rate_per_sec = gen - rem
    dt_sim_sec = 15.0
    next_co2 = max(420.0, current_co2 + rate_per_sec * dt_sim_sec)
    return next_co2, rate_per_sec


def ensure_serial_connection(port: str):
    if "ser" not in st.session_state or not st.session_state.ser.is_open or st.session_state.get("ser_port") != port:
        if "ser" in st.session_state and st.session_state.ser.is_open:
            st.session_state.ser.close()
        st.session_state.ser = serial.Serial(port, 9600, timeout=1)
        st.session_state.ser_port = port
        time.sleep(2.5)


# --- EXECUTION STEP ---
st.session_state.step_count += 1
sim_minutes = round((st.session_state.step_count * 15.0) / 60.0, 2)
prev_vent_state = st.session_state.ai_vent_open

if mode == "Live Arduino Serial":
    try:
        ensure_serial_connection(com_port)
        line = st.session_state.ser.readline().decode("utf-8", errors="ignore").strip()
        parts = line.split(",")
        if len(parts) == 3:
            co2_ai, temp, hum = map(float, parts)
            hist = st.session_state.history
            rate_ai = (co2_ai - hist["co2_with_ai"].iloc[-2]) / 2.0 if len(hist) >= 2 else 0.0
            co2_no_ai = co2_ai
        else:
            st.warning("Connected to Arduino - waiting for valid packet (co2,temp,hum)...")
            time.sleep(1.0)
            st.rerun()
    except Exception as exc:
        st.error(f"Arduino Serial Not Detected on {com_port}: {exc}")
        st.info("Switch mode to 'Class Battle' or 'Interactive Classroom Digital Twin' for hardware-free demo.")
        st.stop()
else:
    temp, hum = 25.5, 55.0
    no_ai_vent = st.session_state.co2_no_ai >= 1550.0
    co2_no_ai, _ = step_physics(
        st.session_state.co2_no_ai, num_students, room_vol_m3, exhale_lps, no_ai_vent, vent_airflow_lps
    )
    st.session_state.co2_no_ai = co2_no_ai

    active_vent = st.session_state.ai_vent_open if auto_vent else manual_window
    co2_ai, rate_ai = step_physics(
        st.session_state.co2_with_ai, num_students, room_vol_m3, exhale_lps, active_vent, vent_airflow_lps
    )
    st.session_state.co2_with_ai = co2_ai

# ML Prediction 1: Time to Brain Fog
X_live = pd.DataFrame([[co2_ai, max(rate_ai, 0.05), temp, hum]], columns=bundle["features"])
pred_sec = 0.0 if co2_ai >= 1200.0 else float(np.clip(time_model.predict(X_live)[0], 0.0, 900.0))

# ML Prediction 2: Cognitive Focus Index
focus_ai = predict_cognitive_focus(co2_ai, temp, hum)
focus_no_ai = predict_cognitive_focus(co2_no_ai, temp, hum)

# AI Closed-Loop Cross-Ventilation Decision
if auto_vent:
    if mode == "Live Arduino Serial":
        if (co2_ai > 700.0 and rate_ai > 2.0) or co2_ai > 850.0:
            st.session_state.ai_vent_open = True
        elif co2_ai <= 615.0:
            st.session_state.ai_vent_open = False
    else:
        if co2_ai > 450.0 and pred_sec < lead_time_sec and rate_ai > 0.15:
            st.session_state.ai_vent_open = True
        elif co2_ai <= 774.0:
            st.session_state.ai_vent_open = False
else:
    st.session_state.ai_vent_open = manual_window

if st.session_state.ai_vent_open:
    st.session_state.vent_open_ticks += 1

if st.session_state.ai_vent_open != prev_vent_state:
    label = "AI Opened Cross-Vent + Fan" if st.session_state.ai_vent_open else "AI Sealed Cross-Vent"
    st.session_state.vent_events.append((sim_minutes, co2_ai, label))

# --- SEND ACTUATOR COMMAND TO ARDUINO ACROSS ALL MODES ---
if sync_hardware:
    try:
        ensure_serial_connection(com_port)
        if mode != "Live Arduino Serial":
            st.session_state.ser.reset_input_buffer()
        st.session_state.ser.write(b"1" if st.session_state.ai_vent_open else b"0")
        hw_status_slot.caption(f"Connected to {com_port} | Sent: `{'1 (OPEN)' if st.session_state.ai_vent_open else '0 (SEALED)'}`")
    except Exception:
        hw_status_slot.caption(f"Hardware offline on {com_port} (simulation running)")
else:
    hw_status_slot.caption("Hardware sync paused")

if mode == "Live Arduino Serial" and sidebar_telemetry_slot is not None:
    sidebar_telemetry_slot.info(
        f"**Live Chamber Sensors ({com_port})**\n\n"
        f"- **CO₂ Level:** `{co2_ai:.0f} ppm` ({rate_ai:+.2f} ppm/s)\n"
        f"- **Temperature:** `{temp:.1f} °C`\n"
        f"- **Humidity:** `{hum:.1f} %`"
    )

new_row = pd.DataFrame([{
    "sim_min": sim_minutes,
    "co2_no_ai": co2_no_ai,
    "co2_with_ai": co2_ai,
    "pred_sec": pred_sec,
    "vent_open": st.session_state.ai_vent_open,
}])
st.session_state.history = pd.concat([st.session_state.history, new_row], ignore_index=True).tail(100)

# --- VISUAL AI WINDOW STATUS INDICATOR ---
if st.session_state.ai_vent_open:
    st.success(
        "**ACTIVE CROSS-VENTILATION: OPEN (DUAL SERVOS + 12V INTAKE FAN ON)** — "
        "Flaps opened and forced outside air intake active to flush CO2 before cognitive drop."
    )
else:
    st.warning(
        "**ACTIVE CROSS-VENTILATION: SEALED (SERVOS CLOSED + FAN OFF)** — "
        "AC cooling conserved while ML models monitor CO2 trajectory and student focus."
    )

# --- KPI METRICS ---
ac_energy_saved = max(0, int(round((1.0 - (st.session_state.vent_open_ticks / st.session_state.step_count)) * 100)))

if mode == "Class Battle: Without ML vs. With AI":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Standard Room CO2 (No ML)", f"{co2_no_ai:.0f} ppm", f"ML Focus: {focus_no_ai}%", delta_color="inverse")
    c2.metric("AeroFocus AI Room CO2", f"{co2_ai:.0f} ppm", f"{rate_ai:+.2f} ppm/s")
    c3.metric("ML Cognitive Focus Saved", f"{focus_ai}%", f"+{focus_ai - focus_no_ai}% vs Standard Room")
    c4.metric("AC Cooling Energy Saved", f"{ac_energy_saved}%", "Targeted pulse ventilation")
elif mode == "Interactive Classroom Digital Twin":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Live Classroom CO2", f"{co2_ai:.0f} ppm", f"{rate_ai:+.2f} ppm/s")
    c2.metric("ML Cognitive Focus Index", f"{focus_ai}%", f"{focus_ai - 100}% vs fresh air")
    c3.metric(
        "ML Predicted Time to Fog",
        "PROTECTED (Vent Open)" if st.session_state.ai_vent_open else ("BREACHED" if co2_ai >= 1200 else f"{pred_sec / 60.0:.1f} min"),
    )
    c4.metric("AC Cooling Energy Saved", f"{ac_energy_saved}%", f"{num_students} Students | {room_vol_m3} m3")
else:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Live Chamber CO2", f"{co2_ai:.0f} ppm", f"{rate_ai:+.2f} ppm/s")
    c2.metric("Temperature (DHT11)", f"{temp:.1f} °C", f"{temp - 24.0:+.1f} °C vs 24°C")
    c3.metric("Humidity (DHT11)", f"{hum:.1f} %", "Relative Humidity")
    c4.metric("ML Cognitive Focus", f"{focus_ai}%", f"{focus_ai - 100}% vs fresh air")
    c5.metric(
        "ML Predicted Time to Fog",
        "PROTECTED (Fan ON)" if st.session_state.ai_vent_open else ("BREACHED" if co2_ai >= 1200 else f"{pred_sec / 60.0:.1f} min"),
    )

# --- PLOTLY CHART ---
hist = st.session_state.history
fig = go.Figure()

if mode == "Class Battle: Without ML vs. With AI":
    fig.add_trace(go.Scatter(
        x=hist["sim_min"], y=hist["co2_no_ai"], mode="lines",
        name="Standard Room (Without ML)", line=dict(color="#d62728", width=3, dash="dot")
    ))

fig.add_trace(go.Scatter(
    x=hist["sim_min"], y=hist["co2_with_ai"], mode="lines+markers",
    name="AeroFocus AI Room", line=dict(color="#1f77b4", width=3)
))

if not hist.empty:
    fig.add_annotation(
        x=hist["sim_min"].iloc[-1],
        y=co2_ai,
        text=f"<b>{co2_ai:.0f} ppm</b>",
        showarrow=True,
        arrowhead=2,
        ax=0,
        ay=-26,
        font=dict(color="#1f77b4", size=12),
    )

if not st.session_state.ai_vent_open and rate_ai > 0.02 and co2_ai < 1200:
    fig.add_trace(go.Scatter(
        x=[sim_minutes, sim_minutes + (pred_sec / 60.0)],
        y=[co2_ai, 1200],
        mode="lines",
        name="ML Predicted Crash Trajectory",
        line=dict(color="#ff7f0e", width=2, dash="dash"),
    ))

if st.session_state.vent_events and not hist.empty:
    min_t = hist["sim_min"].min()
    ev_x = [e[0] for e in st.session_state.vent_events if e[0] >= min_t]
    ev_y = [e[1] for e in st.session_state.vent_events if e[0] >= min_t]
    ev_text = [e[2] for e in st.session_state.vent_events if e[0] >= min_t]
    if ev_x:
        fig.add_trace(go.Scatter(
            x=ev_x, y=ev_y, mode="markers+text", text=ev_text, textposition="top center",
            name="AI Window Action", marker=dict(color="#2ca02c", size=14, symbol="star")
        ))

fig.add_hline(y=1200, line_dash="dash", line_color="red", annotation_text="Brain-Fog Threshold (1200 ppm)")
fig.update_layout(
    xaxis_title="Simulated Lecture Timeline (Minutes)",
    yaxis_title="CO2 Concentration (ppm)",
    yaxis_range=[380, 1850],
    height=420,
)
st.plotly_chart(fig, use_container_width=True)

if st.checkbox("Run Live Simulation", value=True):
    time.sleep(1.0)
    st.rerun()