"""Tampilan Pemantauan Real-Time — Telemetri Sensor, Prediksi ML, Cermin OLED/Aktuator, dan Grafik Historis."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import ALERT_CLASSES, PREDICTION_TIMEOUT_SEC, SIMULATION_PRESETS, WAITING_STATUS
from src.database import fetch_recent_telemetry
from src.iot_client import IoTBridge
from src.styles import (
    plotly_base_layout,
    render_hardware_mirror_html,
    render_html,
    render_page_header,
    status_pill,
)


def _format_delta(current: float, previous: float | None, unit: str, digits: int = 1) -> str:
    if previous is None:
        return "Data pertama"
    diff = current - previous
    sign = "+" if diff > 0 else ""
    return f"{sign}{diff:.{digits}f}{unit} dari sebelumnya"


def _build_main_timeseries_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()

    ts_labels = pd.to_datetime(df["timestamp"], errors="coerce")
    x_axis = ts_labels.dt.strftime("%H:%M:%S").fillna(df["timestamp"])

    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=df["gas_adc"],
            name="Gas/Asap MQ-2 (ADC)",
            mode="lines",
            line={"color": "#C2410C", "width": 2.2},
            fill="tozeroy",
            fillcolor="rgba(194, 65, 12, 0.06)",
            yaxis="y1",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=df["temperature_c"],
            name="Suhu DHT11 (°C)",
            mode="lines",
            line={"color": "#18181B", "width": 1.6},
            yaxis="y2",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=df["humidity_pct"],
            name="Kelembapan DHT11 (%)",
            mode="lines",
            line={"color": "#1F5A43", "width": 1.5, "dash": "dot"},
            yaxis="y2",
        )
    )

    layout = plotly_base_layout(height=340)
    layout.update(
        {
            "xaxis": {
                "showgrid": False,
                "tickfont": {"family": "JetBrains Mono, monospace", "size": 11, "color": "#71717A"},
                "linecolor": "rgba(24, 24, 27, 0.09)",
                "nticks": 8,
            },
            "yaxis": {
                "title": {"text": "MQ-2 (ADC)", "font": {"size": 11, "color": "#71717A"}},
                "range": [0, 4100],
                "tickvals": [0, 1000, 2000, 3000, 4000],
                "gridcolor": "rgba(24, 24, 27, 0.07)",
                "zeroline": False,
                "tickfont": {"family": "JetBrains Mono, monospace", "size": 11, "color": "#71717A"},
            },
            "yaxis2": {
                "title": {"text": "Suhu (°C) / Kelembapan (%)", "font": {"size": 11, "color": "#71717A"}},
                "overlaying": "y",
                "side": "right",
                "range": [0, 100],
                "tickvals": [0, 25, 50, 75, 100],
                "showgrid": False,
                "tickfont": {"family": "JetBrains Mono, monospace", "size": 11, "color": "#71717A"},
            },
        }
    )
    fig.update_layout(**layout)
    return fig


def render_monitor_view(bridge: IoTBridge, active_mode: str) -> None:
    snap = bridge.get_snapshot()
    model_meta = snap["model_meta"]
    latest = snap["latest"]
    is_waiting = snap["is_waiting"]
    age_sec = snap["age_sec"]

    if snap["mqtt_connected"]:
        conn_pill = status_pill(f"MQTT {snap['mqtt_host']}", "#1E6B47", mono=True)
    elif snap["serial_connected"]:
        conn_pill = status_pill(f"Serial {snap['serial_port']}", "#1E6B47", mono=True)
    elif active_mode == "Simulasi":
        conn_pill = status_pill("Mode Simulasi", "#A15C07")
    else:
        conn_pill = status_pill("Menunggu perangkat", "#71717A")

    if snap["model_loaded"]:
        model_pill = status_pill(f"{model_meta.get('filename', 'navya_model.joblib')}", "#1F5A43", mono=True)
    else:
        model_pill = status_pill("Model belum dimuat", "#A15C07")
    rx_pill = status_pill(f"RX {snap['rx_count']} · TX {snap['tx_count']}", mono=True)

    render_page_header(
        title="Pemantauan",
        subtitle="Sensor DHT11, MQ-2, prediksi model .joblib, dan aktuator ESP32",
        pills_html=f"{conn_pill}{model_pill}{rx_pill}",
    )

    if active_mode == "Simulasi":
        with st.container(border=True):
            render_html(
                '<div class="ns-panel-head" style="margin-bottom:8px;">'
                '<span class="ns-panel-title">Simulasi Sensor</span>'
                '<span class="ns-panel-meta">Mode tanpa MQTT / hardware</span>'
                "</div>"
            )
            sim_c1, sim_c2, sim_c3 = st.columns([2.2, 1.0, 1.0])
            with sim_c1:
                preset = st.selectbox(
                    "Skenario",
                    options=list(SIMULATION_PRESETS.keys()) + ["Input manual"],
                    key="sim_preset_select",
                    label_visibility="collapsed",
                )
            with sim_c2:
                send_one = st.button("Kirim 1x", type="primary", width="stretch")
            with sim_c3:
                send_burst = st.button("Kirim 10x", width="stretch")
            forward_hw = st.checkbox(
                "Kirim PRED hasil simulasi ke MQTT ESP32",
                value=False,
            )

            manual_temp, manual_hum, manual_gas = 32.0, 54.0, 950
            if preset == "Input manual":
                m1, m2, m3 = st.columns(3)
                with m1:
                    manual_temp = st.slider("Suhu DHT11 (C)", 18.0, 60.0, 32.0, 0.5)
                with m2:
                    manual_hum = st.slider("Kelembapan DHT11 (%)", 10.0, 95.0, 54.0, 1.0)
                with m3:
                    manual_gas = st.slider("Gas/Asap MQ-2 (ADC)", 50, 4095, 950, 10)

            if send_one:
                if preset == "Input manual":
                    bridge.emit_simulated_reading(
                        temperature_c=manual_temp,
                        humidity_pct=manual_hum,
                        gas_adc=manual_gas,
                        forward_to_hardware=forward_hw,
                    )
                else:
                    bridge.emit_simulated_reading(preset_name=preset, forward_to_hardware=forward_hw)
                st.rerun()

            if send_burst:
                if preset == "Input manual":
                    for i in range(10):
                        bridge.emit_simulated_reading(
                            temperature_c=min(60.0, manual_temp + (i - 4) * 0.4),
                            humidity_pct=max(10.0, manual_hum - (i - 4) * 0.8),
                            gas_adc=min(4095.0, max(50.0, manual_gas + (i - 4) * 35)),
                            forward_to_hardware=False,
                        )
                else:
                    for _ in range(10):
                        bridge.emit_simulated_reading(preset_name=preset, forward_to_hardware=False)
                st.rerun()

    df_hist = fetch_recent_telemetry(limit=120)

    temp_val = latest.temperature_c if latest else (float(df_hist["temperature_c"].iloc[-1]) if not df_hist.empty else None)
    hum_val = latest.humidity_pct if latest else (float(df_hist["humidity_pct"].iloc[-1]) if not df_hist.empty else None)
    gas_val = latest.gas_adc if latest else (float(df_hist["gas_adc"].iloc[-1]) if not df_hist.empty else None)

    prev_temp = float(df_hist["temperature_c"].iloc[-2]) if len(df_hist) >= 2 else None
    prev_hum = float(df_hist["humidity_pct"].iloc[-2]) if len(df_hist) >= 2 else None
    prev_gas = float(df_hist["gas_adc"].iloc[-2]) if len(df_hist) >= 2 else None

    t_display = f"{temp_val:.1f}" if temp_val is not None else "--.-"
    h_display = f"{hum_val:.1f}" if hum_val is not None else "--.-"
    g_display = f"{int(round(gas_val))}" if gas_val is not None else "----"

    t_delta = _format_delta(temp_val, prev_temp, " °C", 1) if temp_val is not None else "Menunggu data sensor"
    h_delta = _format_delta(hum_val, prev_hum, "%", 1) if hum_val is not None else "Menunggu data sensor"
    g_delta = _format_delta(gas_val, prev_gas, " ADC", 0) if gas_val is not None else "Skala ADC 12-bit (0-4095)"

    render_html(
        f"""
        <div class="ns-stat-grid">
            <div class="ns-stat-card">
                <div class="ns-stat-label">
                    <span>Suhu (DHT11)</span>
                    <span class="ns-stat-pin">GPIO33</span>
                </div>
                <div class="ns-stat-value-row">
                    <span class="ns-stat-value">{t_display}</span>
                    <span class="ns-stat-unit">°C</span>
                </div>
                <div class="ns-stat-delta">{t_delta}</div>
            </div>
            <div class="ns-stat-card">
                <div class="ns-stat-label">
                    <span>Kelembapan (DHT11)</span>
                    <span class="ns-stat-pin">GPIO33</span>
                </div>
                <div class="ns-stat-value-row">
                    <span class="ns-stat-value">{h_display}</span>
                    <span class="ns-stat-unit">%</span>
                </div>
                <div class="ns-stat-delta">{h_delta}</div>
            </div>
            <div class="ns-stat-card">
                <div class="ns-stat-label">
                    <span>Asap & Gas (MQ-2)</span>
                    <span class="ns-stat-pin">GPIO34</span>
                </div>
                <div class="ns-stat-value-row">
                    <span class="ns-stat-value">{g_display}</span>
                    <span class="ns-stat-unit">ADC</span>
                </div>
                <div class="ns-stat-delta">{g_delta}</div>
            </div>
        </div>
        """
    )

    col_chart, col_pred = st.columns([1.85, 1.0], gap="large")

    with col_chart:
        with st.container(border=True):
            render_html(
                """
                <div class="ns-panel-head">
                    <span class="ns-panel-title">Grafik Sensor</span>
                    <span class="ns-panel-meta">120 titik terakhir</span>
                </div>
                """
            )
            if df_hist.empty:
                render_html(
                    """
                    <div class="ns-empty-state" style="border:none;padding:12px 4px;">
                        <div class="ns-empty-title">Belum ada data sensor</div>
                        <div class="ns-empty-body">
                            Hubungkan MQTT / Serial di sidebar atau tekan Kirim 1x di panel Simulasi.
                        </div>
                    </div>
                    """
                )
            else:
                fig = _build_main_timeseries_chart(df_hist)
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        if not df_hist.empty:
            with st.container(border=True):
                render_html(
                    """
                    <div class="ns-panel-head">
                        <span class="ns-panel-title">Log Pembacaan & Prediksi Terbaru</span>
                        <span class="ns-panel-meta">Tersimpan otomatis di SQLite</span>
                    </div>
                    """
                )
                recent_view = df_hist.tail(12).iloc[::-1][
                    ["timestamp", "source", "temperature_c", "humidity_pct", "gas_adc", "predicted_label", "confidence", "pred_command"]
                ].copy()
                recent_view["timestamp"] = pd.to_datetime(recent_view["timestamp"], errors="coerce").dt.strftime("%H:%M:%S").fillna(recent_view["timestamp"])
                recent_view["predicted_label"] = recent_view["predicted_label"].fillna("—").replace({"None": "—", "": "—"})
                recent_view["confidence"] = recent_view["confidence"].apply(lambda x: f"{x * 100:.1f}%" if pd.notna(x) else "—")
                recent_view["pred_command"] = recent_view["pred_command"].fillna("—").replace({"None": "—", "": "—"})
                recent_view.columns = ["Waktu", "Sumber", "Suhu (°C)", "Kelembapan (%)", "Gas (ADC)", "Status ML", "Keyakinan", "Perintah"]
                st.dataframe(recent_view, width="stretch", hide_index=True, height=260)

    with col_pred:
        pred_obj = latest.prediction if latest else None
        cls_id = pred_obj.class_id if pred_obj else None
        conf_val = pred_obj.confidence if pred_obj else None
        probs = pred_obj.probabilities if pred_obj else {ALERT_CLASSES[c].name: 0.0 for c in [0, 1, 2, 3]}

        if not snap["model_loaded"]:
            st_color = "#A15C07"
            st_bg = "#FDF5E6"
            st_border = "#F0D8A8"
            st_title = "Model belum dimuat"
            st_conf_str = "—"
            st_desc = "Unggah file .joblib di menu Model ML untuk mengaktifkan klasifikasi dan perintah PRED."
            cmd_tag = "NO MODEL"
        elif pred_obj is None or is_waiting:
            st_color = WAITING_STATUS["color"]
            st_bg = WAITING_STATUS["bg_tint"]
            st_border = WAITING_STATUS["border_tint"]
            st_title = WAITING_STATUS["name"]
            st_conf_str = f">{int(PREDICTION_TIMEOUT_SEC)}d" if pred_obj is not None else "—"
            st_desc = (
                f"Tidak ada data baru selama {age_sec:.0f} detik. LED dan buzzer dimatikan."
                if age_sec is not None
                else "Menunggu data pertama dari ESP32 atau simulator."
            )
            cmd_tag = "MENUNGGU"
        else:
            spec = ALERT_CLASSES[cls_id]
            st_color = spec.color
            st_bg = spec.bg_tint
            st_border = spec.border_tint
            st_title = f"Kelas {cls_id} · {spec.name}"
            st_conf_str = f"{conf_val * 100:.1f}%"
            st_desc = spec.description
            cmd_tag = spec.pred_command

        prob_rows_html = []
        for cid in [0, 1, 2, 3]:
            c_spec = ALERT_CLASSES[cid]
            p_val = float(probs.get(c_spec.name, 0.0))
            p_pct = max(0.0, min(100.0, p_val * 100.0))
            bar_color = c_spec.color if (not is_waiting and cls_id == cid) else "#A1A1AA"
            prob_rows_html.append(
                f"""
                <div class="ns-prob-row">
                    <span class="ns-prob-label">{c_spec.name}</span>
                    <div class="ns-prob-track">
                        <div class="ns-prob-fill" style="width:{p_pct:.1f}%;background:{bar_color};"></div>
                    </div>
                    <span class="ns-prob-val">{p_pct:.1f}%</span>
                </div>
                """
            )

        hw_mirror_html = render_hardware_mirror_html(
            temperature_c=temp_val,
            humidity_pct=hum_val,
            gas_adc=gas_val,
            class_id=cls_id,
            confidence=conf_val,
            is_waiting=is_waiting,
        )

        age_meta = f"{age_sec:.1f}d" if age_sec is not None else "Standby"
        render_html(
            f"""
            <div class="ns-panel">
                <div class="ns-panel-head">
                    <span class="ns-panel-title">Prediksi Model ML</span>
                    <span class="ns-panel-meta">{cmd_tag} · {age_meta}</span>
                </div>
                <div class="ns-status-box" style="background:{st_bg};border-color:{st_border};">
                    <div class="ns-status-top">
                        <span class="ns-status-name" style="color:{st_color};">
                            <span class="ns-dot" style="background:{st_color};width:8px;height:8px;"></span>
                            {st_title}
                        </span>
                        <span class="ns-status-conf" style="color:{st_color};">{st_conf_str}</span>
                    </div>
                    <div class="ns-status-desc">{st_desc}</div>
                </div>
                <div style="font-size:0.78rem;font-weight:500;color:#52525B;margin-bottom:8px;">
                    Distribusi probabilitas kelas
                </div>
                <div class="ns-prob-list">
                    {"".join(prob_rows_html)}
                </div>
                <div style="font-size:0.78rem;font-weight:500;color:#52525B;margin-bottom:8px;">
                    Perangkat Keras ESP32 · OLED 128×64
                </div>
                {hw_mirror_html}
            </div>
            """
        )

        render_html(
            """
            <div class="ns-disclaimer">
                MQ-2 dicatu 3.3V (GPIO34) · keluaran berupa nilai ADC 0–4095, bukan ppm.
            </div>
            """
        )
