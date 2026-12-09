"""Tampilan Pemantauan Real-Time — Gaya Web Modern Serba Biru."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    ALERT_CLASSES,
    EMERGENCY_CONTACTS,
    KARHUTLA_FIELD_CHECKLIST,
    PREDICTION_TIMEOUT_SEC,
    SIMULATION_PRESETS,
    WAITING_STATUS,
    build_emergency_report_text,
)
from src.database import fetch_recent_telemetry
from src.iot_client import IoTBridge
from src.styles import (
    ICONS,
    plotly_base_layout,
    render_hardware_mirror_html,
    render_html,
    render_page_header,
    status_pill,
)


def _format_delta(current: float, previous: float | None, unit: str, digits: int = 1) -> str:
    if previous is None:
        return "Pembacaan pertama"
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
            mode="lines+markers",
            marker={"size": 4, "color": "#2563EB"},
            line={"color": "#2563EB", "width": 2.6},
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.10)",
            yaxis="y1",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=df["temperature_c"],
            name="Suhu DHT11 (°C)",
            mode="lines",
            line={"color": "#0F172A", "width": 2.1},
            yaxis="y2",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=df["humidity_pct"],
            name="Kelembapan DHT11 (%)",
            mode="lines",
            line={"color": "#60A5FA", "width": 2.1, "dash": "dot"},
            yaxis="y2",
        )
    )

    fig.add_hline(y=2000, line_dash="dash", line_color="#93C5FD", line_width=1.4)
    fig.add_hline(y=2800, line_dash="dash", line_color="#1D4ED8", line_width=1.6)

    layout = plotly_base_layout(height=330)
    layout.update(
        {
            "xaxis": {
                "showgrid": False,
                "tickfont": {"family": "JetBrains Mono, monospace", "size": 12, "color": "#0F172A"},
                "linecolor": "#E2E8F0",
                "nticks": 8,
            },
            "yaxis": {
                "title": {"text": "MQ-2 (ADC)", "font": {"size": 12, "color": "#2563EB"}},
                "range": [0, 4150],
                "tickvals": [0, 1000, 2000, 3000, 4000],
                "gridcolor": "#F1F5F9",
                "zeroline": False,
                "tickfont": {"family": "JetBrains Mono, monospace", "size": 12, "color": "#0F172A"},
            },
            "yaxis2": {
                "title": {"text": "Suhu (°C) / Kelembapan (%)", "font": {"size": 12, "color": "#475569"}},
                "overlaying": "y",
                "side": "right",
                "range": [0, 100],
                "tickvals": [0, 25, 50, 75, 100],
                "showgrid": False,
                "tickfont": {"family": "JetBrains Mono, monospace", "size": 12, "color": "#0F172A"},
            },
        }
    )
    fig.update_layout(**layout)
    return fig


def _build_status_timeline_chart(df: pd.DataFrame) -> go.Figure:
    work = df.dropna(subset=["predicted_class"]).copy()
    fig = go.Figure()
    if work.empty:
        layout = plotly_base_layout(height=195)
        fig.update_layout(**layout)
        return fig

    ts_labels = pd.to_datetime(work["timestamp"], errors="coerce")
    x_axis = ts_labels.dt.strftime("%H:%M:%S").fillna(work["timestamp"])
    classes = work["predicted_class"].astype(int).tolist()
    blue_shades = {0: "#93C5FD", 1: "#60A5FA", 2: "#3B82F6", 3: "#1D4ED8"}
    colors = [blue_shades.get(c, "#CBD5E1") for c in classes]
    labels = [ALERT_CLASSES[c].name if c in ALERT_CLASSES else "-" for c in classes]

    fig.add_trace(
        go.Bar(
            x=x_axis,
            y=[c + 1 for c in classes],
            marker={"color": colors, "line": {"width": 0}},
            customdata=labels,
            hovertemplate="Waktu: %{x}<br>Status: %{customdata}<extra></extra>",
            showlegend=False,
        )
    )
    layout = plotly_base_layout(height=195)
    layout.update(
        {
            "margin": {"l": 76, "r": 20, "t": 12, "b": 34},
            "xaxis": {
                "showgrid": False,
                "tickfont": {"family": "JetBrains Mono, monospace", "size": 11, "color": "#0F172A"},
                "nticks": 8,
            },
            "yaxis": {
                "range": [0, 4.4],
                "tickvals": [1, 2, 3, 4],
                "ticktext": ["Aman", "Waspada", "Siaga", "Bahaya"],
                "gridcolor": "#F1F5F9",
                "tickfont": {"size": 12, "color": "#0F172A"},
            },
        }
    )
    fig.update_layout(**layout)
    return fig


def _render_alert_banner(class_id: int | None, is_waiting: bool, latest_dict: dict | None) -> None:
    if is_waiting or class_id is None or class_id not in ALERT_CLASSES or class_id == 0:
        return
    spec = ALERT_CLASSES[class_id]
    temp_s = f"{latest_dict['temperature_c']:.1f}°C" if latest_dict else "-"
    gas_s = f"{int(round(latest_dict['gas_adc']))} ADC" if latest_dict else "-"
    render_html(
        f"""
        <div class="ns-alert-banner" style="background:#EFF6FF;border-color:#2563EB;">
            <div class="ns-alert-banner-left">
                <span style="color:#1D4ED8;display:inline-flex;">{ICONS['alert']}</span>
                <div>
                    <div class="ns-alert-banner-title" style="color:#1E3A8A;">
                        PERINGATAN {spec.short_code} (Kelas {spec.class_id}) · Suhu {temp_s} · Gas {gas_s}
                    </div>
                    <div class="ns-alert-banner-sub">{spec.recommended_action}</div>
                </div>
            </div>
            <div class="ns-alert-banner-actions">
                <a href="tel:113" class="ns-emg-btn" style="padding:8px 14px;flex-direction:row;align-items:center;gap:6px;background:#FFFFFF;">
                    {ICONS['phone']} <span>Damkar 113</span>
                </a>
                <a href="tel:110" class="ns-emg-btn" style="padding:8px 14px;flex-direction:row;align-items:center;gap:6px;background:#FFFFFF;">
                    {ICONS['phone']} <span>Polisi 110</span>
                </a>
                <a href="tel:119" class="ns-emg-btn" style="padding:8px 14px;flex-direction:row;align-items:center;gap:6px;background:#FFFFFF;">
                    {ICONS['phone']} <span>RS 119</span>
                </a>
            </div>
        </div>
        """
    )


def render_monitor_view(bridge: IoTBridge, active_mode: str) -> None:
    snap = bridge.get_snapshot()
    model_meta = snap["model_meta"]
    latest = snap["latest"]
    is_waiting = snap["is_waiting"]
    age_sec = snap["age_sec"]

    if snap["mqtt_connected"]:
        conn_pill = status_pill(f"MQTT {snap['mqtt_host']}", "#2563EB", mono=True)
    elif snap["serial_connected"]:
        conn_pill = status_pill(f"Serial {snap['serial_port']}", "#2563EB", mono=True)
    elif active_mode == "Simulasi":
        conn_pill = status_pill("Mode Simulasi", "#3B82F6")
    else:
        conn_pill = status_pill("Menunggu perangkat", "#94A3B8")

    if snap["model_loaded"]:
        model_pill = status_pill(f"{model_meta.get('filename', 'navya_model.joblib')}", "#2563EB", mono=True)
    else:
        model_pill = status_pill("Model belum dimuat", "#60A5FA")
    rx_pill = status_pill(f"RX {snap['rx_count']} · TX {snap['tx_count']}", "#2563EB", mono=True)

    render_page_header(
        title="Pemantauan Real-Time",
        subtitle="Workspace telemetri sensor DHT11 & MQ-2, prediksi AI 4 kelas, dan pusat tanggap darurat Karhutla",
        pills_html=f"{conn_pill}{model_pill}{rx_pill}",
    )

    df_hist = fetch_recent_telemetry(limit=120)

    temp_val = latest.temperature_c if latest else (float(df_hist["temperature_c"].iloc[-1]) if not df_hist.empty else None)
    hum_val = latest.humidity_pct if latest else (float(df_hist["humidity_pct"].iloc[-1]) if not df_hist.empty else None)
    gas_val = latest.gas_adc if latest else (float(df_hist["gas_adc"].iloc[-1]) if not df_hist.empty else None)

    latest_dict = None
    if latest is not None:
        latest_dict = {
            "timestamp": latest.timestamp,
            "source": latest.source,
            "temperature_c": latest.temperature_c,
            "humidity_pct": latest.humidity_pct,
            "gas_adc": latest.gas_adc,
            "predicted_class": latest.prediction.class_id if latest.prediction else None,
            "predicted_label": latest.prediction.label if latest.prediction else None,
            "confidence": latest.prediction.confidence if latest.prediction else None,
        }
    elif not df_hist.empty:
        last_row = df_hist.iloc[-1]
        latest_dict = {
            "timestamp": str(last_row["timestamp"]),
            "source": str(last_row["source"]),
            "temperature_c": float(last_row["temperature_c"]),
            "humidity_pct": float(last_row["humidity_pct"]),
            "gas_adc": float(last_row["gas_adc"]),
            "predicted_class": int(last_row["predicted_class"]) if pd.notna(last_row["predicted_class"]) else None,
            "predicted_label": str(last_row["predicted_label"]) if pd.notna(last_row["predicted_label"]) else None,
            "confidence": float(last_row["confidence"]) if pd.notna(last_row["confidence"]) else None,
        }

    pred_obj = latest.prediction if latest else None
    cls_id = pred_obj.class_id if pred_obj else (latest_dict.get("predicted_class") if latest_dict else None)

    _render_alert_banner(cls_id, is_waiting, latest_dict)

    if active_mode == "Simulasi":
        with st.container(border=True):
            render_html(
                '<div class="ns-panel-head" style="margin-bottom:10px;">'
                '<span class="ns-panel-title">Panel Simulasi Sensor</span>'
                '<span class="ns-panel-meta">Mode tanpa hardware / MQTT</span>'
                "</div>"
            )
            sim_c1, sim_c2, sim_c3 = st.columns([2.1, 1.0, 1.0])
            with sim_c1:
                preset = st.selectbox(
                    "Skenario Simulasi",
                    options=list(SIMULATION_PRESETS.keys()) + ["Input manual"],
                    key="sim_preset_select",
                    label_visibility="collapsed",
                )
            with sim_c2:
                send_one = st.button("Kirim 1x Data", type="primary", width="stretch")
            with sim_c3:
                send_burst = st.button("Kirim 10x Data", width="stretch")
            forward_hw = st.checkbox("Teruskan perintah PRED hasil simulasi ke MQTT ESP32", value=False)

            manual_temp, manual_hum, manual_gas = 32.0, 54.0, 950
            if preset == "Input manual":
                m1, m2, m3 = st.columns(3)
                with m1:
                    manual_temp = st.slider("Suhu DHT11 (°C)", 18.0, 60.0, 32.0, 0.5)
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

    prev_temp = float(df_hist["temperature_c"].iloc[-2]) if len(df_hist) >= 2 else None
    prev_hum = float(df_hist["humidity_pct"].iloc[-2]) if len(df_hist) >= 2 else None
    prev_gas = float(df_hist["gas_adc"].iloc[-2]) if len(df_hist) >= 2 else None

    t_display = f"{temp_val:.1f}" if temp_val is not None else "--.-"
    h_display = f"{hum_val:.1f}" if hum_val is not None else "--.-"
    g_display = f"{int(round(gas_val))}" if gas_val is not None else "----"

    t_delta = _format_delta(temp_val, prev_temp, " °C", 1) if temp_val is not None else "Menunggu data sensor"
    h_delta = _format_delta(hum_val, prev_hum, "%", 1) if hum_val is not None else "Menunggu data sensor"
    g_delta = _format_delta(gas_val, prev_gas, " ADC", 0) if gas_val is not None else "Skala ADC 12-bit (0–4095)"

    t_tag = "Normal"
    if temp_val is not None:
        t_tag = "Tinggi" if temp_val >= 42 else ("Hangat" if temp_val >= 34 else "Normal")

    h_tag = "Stabil"
    if hum_val is not None:
        h_tag = "Kering" if hum_val < 35 else ("Sedang" if hum_val < 50 else "Stabil")

    g_tag = "Aman"
    if gas_val is not None:
        g_tag = "Pekat" if gas_val >= 2500 else ("Tinggi" if gas_val >= 1500 else ("Naik" if gas_val >= 800 else "Aman"))

    render_html(
        f"""
        <div class="ns-stat-grid">
            <div class="ns-stat-card">
                <div class="ns-stat-label">
                    <span>Suhu Udara (DHT11)</span>
                    <span class="ns-stat-pin">GPIO33</span>
                </div>
                <div class="ns-stat-value-row">
                    <div class="ns-stat-num">
                        <span class="ns-stat-value">{t_display}</span>
                        <span class="ns-stat-unit">°C</span>
                    </div>
                    <span class="ns-stat-tag" style="background:#EFF6FF;color:#1D4ED8;">{t_tag}</span>
                </div>
                <div class="ns-stat-delta">{t_delta}</div>
            </div>
            <div class="ns-stat-card">
                <div class="ns-stat-label">
                    <span>Kelembapan Udara (DHT11)</span>
                    <span class="ns-stat-pin">GPIO33</span>
                </div>
                <div class="ns-stat-value-row">
                    <div class="ns-stat-num">
                        <span class="ns-stat-value">{h_display}</span>
                        <span class="ns-stat-unit">%</span>
                    </div>
                    <span class="ns-stat-tag" style="background:#EFF6FF;color:#1D4ED8;">{h_tag}</span>
                </div>
                <div class="ns-stat-delta">{h_delta}</div>
            </div>
            <div class="ns-stat-card">
                <div class="ns-stat-label">
                    <span>Asap &amp; Gas (MQ-2)</span>
                    <span class="ns-stat-pin">GPIO34</span>
                </div>
                <div class="ns-stat-value-row">
                    <div class="ns-stat-num">
                        <span class="ns-stat-value">{g_display}</span>
                        <span class="ns-stat-unit">ADC</span>
                    </div>
                    <span class="ns-stat-tag" style="background:#EFF6FF;color:#1D4ED8;">{g_tag}</span>
                </div>
                <div class="ns-stat-delta">{g_delta}</div>
            </div>
        </div>
        """
    )

    col_chart, col_pred = st.columns([1.82, 1.0], gap="large")

    with col_chart:
        with st.container(border=True):
            render_html(
                """
                <div class="ns-panel-head">
                    <span class="ns-panel-title">Grafik Tren Sensor Real-Time</span>
                    <span class="ns-panel-meta">120 titik terakhir</span>
                </div>
                """
            )
            if df_hist.empty:
                render_html(
                    """
                    <div class="ns-empty-state">
                        <div class="ns-empty-title">Belum Ada Data Sensor Masuk</div>
                        <div class="ns-empty-body">
                            Pastikan ESP32 menyala atau pilih mode <strong>Simulasi</strong> di menu sebelah kiri lalu klik <strong>Kirim 1x Data</strong> untuk melihat grafik dan prediksi AI berjalan.
                        </div>
                    </div>
                    """
                )
            else:
                st.plotly_chart(_build_main_timeseries_chart(df_hist), width="stretch", config={"displayModeBar": False})

        if not df_hist.empty:
            with st.container(border=True):
                render_html(
                    """
                    <div class="ns-panel-head">
                        <span class="ns-panel-title">Timeline Status Prediksi AI (4 Kelas)</span>
                        <span class="ns-panel-meta">Aman · Waspada · Siaga · Bahaya</span>
                    </div>
                    """
                )
                if df_hist["predicted_class"].dropna().empty:
                    render_html(
                        """
                        <div class="ns-empty-state">
                            <div class="ns-empty-title">Menunggu Prediksi Model AI</div>
                            <div class="ns-empty-body">
                                Data sensor sudah masuk, namun belum ada hasil klasifikasi. Muat file <strong>.joblib</strong> di menu <strong>Model ML</strong> agar timeline 4 kelas tampil di sini.
                            </div>
                        </div>
                        """
                    )
                else:
                    st.plotly_chart(_build_status_timeline_chart(df_hist), width="stretch", config={"displayModeBar": False})

            with st.container(border=True):
                h_log1, h_log2 = st.columns([2.1, 1.0])
                with h_log1:
                    render_html(
                        """
                        <div class="ns-panel-head" style="margin-bottom:4px;">
                            <span class="ns-panel-title">Catatan Pembacaan &amp; Prediksi Terbaru</span>
                        </div>
                        """
                    )
                with h_log2:
                    st.download_button(
                        "Unduh Log CSV",
                        data=df_hist.to_csv(index=False).encode("utf-8"),
                        file_name="live_log_navya_satya.csv",
                        mime="text/csv",
                        width="stretch",
                    )

                recent_view = df_hist.tail(12).iloc[::-1][
                    ["timestamp", "source", "temperature_c", "humidity_pct", "gas_adc", "predicted_label", "confidence", "pred_command"]
                ].copy()
                recent_view["timestamp"] = pd.to_datetime(recent_view["timestamp"], errors="coerce").dt.strftime("%H:%M:%S").fillna(recent_view["timestamp"])
                recent_view["predicted_label"] = recent_view["predicted_label"].fillna("—").replace({"None": "—", "": "—"})
                recent_view["confidence"] = recent_view["confidence"].apply(lambda x: f"{x * 100:.1f}%" if pd.notna(x) else "—")
                recent_view["pred_command"] = recent_view["pred_command"].fillna("—").replace({"None": "—", "": "—"})
                recent_view.columns = ["Waktu", "Sumber", "Suhu (°C)", "Kelembapan (%)", "Gas (ADC)", "Status AI", "Keyakinan", "Perintah"]
                st.dataframe(recent_view, width="stretch", hide_index=True, height=240)

    with col_pred:
        with st.container(border=True):
            conf_val = pred_obj.confidence if pred_obj else None
            probs = pred_obj.probabilities if pred_obj else {ALERT_CLASSES[c].name: 0.0 for c in [0, 1, 2, 3]}

            if not snap["model_loaded"]:
                st_color, st_bg = "#1D4ED8", "#EFF6FF"
                st_title = "Model Belum Dimuat"
                st_conf_str = "—"
                st_desc = "Unggah file .joblib di menu Model ML untuk mengaktifkan prediksi."
                cmd_tag = "NO MODEL"
            elif pred_obj is None or is_waiting:
                st_color, st_bg = "#1D4ED8", "#EFF6FF"
                st_title = WAITING_STATUS["name"]
                st_conf_str = f">{int(PREDICTION_TIMEOUT_SEC)}d" if pred_obj is not None else "—"
                st_desc = (
                    f"Tidak ada data baru selama {age_sec:.0f} detik. LED dan buzzer dimatikan."
                    if age_sec is not None
                    else "Menunggu data pertama dari ESP32 atau simulator."
                )
                cmd_tag = "MENUNGGU"
            else:
                spec = ALERT_CLASSES[pred_obj.class_id]
                st_color = "#1D4ED8" if pred_obj.class_id < 2 else spec.color
                st_bg = "#EFF6FF" if pred_obj.class_id < 2 else spec.bg_tint
                st_title = f"Kelas {pred_obj.class_id} · {spec.name}"
                st_conf_str = f"{conf_val * 100:.1f}%"
                st_desc = spec.description
                cmd_tag = spec.pred_command

            prob_rows_html = []
            for cid in [0, 1, 2, 3]:
                c_spec = ALERT_CLASSES[cid]
                p_val = float(probs.get(c_spec.name, 0.0))
                p_pct = max(0.0, min(100.0, p_val * 100.0))
                bar_color = "#2563EB" if (not is_waiting and pred_obj and pred_obj.class_id == cid) else "#CBD5E1"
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
                class_id=pred_obj.class_id if pred_obj else None,
                confidence=conf_val,
                is_waiting=is_waiting,
            )

            age_meta = f"{age_sec:.1f}d" if age_sec is not None else "Standby"
            render_html(
                f"""
                <div class="ns-panel-head">
                    <span class="ns-panel-title">Prediksi Model AI</span>
                    <span class="ns-panel-meta">{cmd_tag} · {age_meta}</span>
                </div>
                <div class="ns-status-box" style="background:{st_bg};">
                    <div class="ns-status-top">
                        <span class="ns-status-name" style="color:{st_color};">
                            <span class="ns-dot" style="background:{st_color};width:10px;height:10px;"></span>
                            {st_title}
                        </span>
                        <span class="ns-status-conf" style="color:{st_color};">{st_conf_str}</span>
                    </div>
                    <div class="ns-status-desc">{st_desc}</div>
                </div>
                <div style="font-size:0.86rem;font-weight:700;color:#0F172A;margin-bottom:8px;">
                    Distribusi Probabilitas Kelas
                </div>
                <div class="ns-prob-list">
                    {"".join(prob_rows_html)}
                </div>
                <div style="font-size:0.86rem;font-weight:700;color:#0F172A;margin-bottom:8px;">
                    Cermin Perangkat Keras ESP32 · OLED 128×64
                </div>
                {hw_mirror_html}
                """
            )

        render_html(
            """
            <div class="ns-disclaimer">
                <strong>Catatan Keselamatan:</strong> MQ-2 dicatu 3.3V (GPIO34) dengan skala ADC 0–4095. Rekomendasi AI bersifat pendukung keputusan dan bukan pengganti alarm kebakaran resmi.
            </div>
            """
        )

    # ---------------- PANEL TANGGAP DARURAT & KONTAK PENTING KARHUTLA ----------------
    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        render_html(
            """
            <div class="ns-panel-head">
                <span class="ns-panel-title">Pusat Tanggap Darurat &amp; Kontak Penting Kebakaran Hutan</span>
                <span class="ns-panel-meta">Panggilan cepat · Laporan insiden</span>
            </div>
            """
        )

        cards_html = []
        for c in EMERGENCY_CONTACTS:
            cards_html.append(
                f"""
                <a href="tel:{c.number}" class="ns-emg-btn">
                    <div class="ns-emg-top">
                        <span style="display:inline-flex;align-items:center;gap:6px;color:#0F172A;">{ICONS['phone']}{c.title}</span>
                        <span class="ns-emg-num">{c.number}</span>
                    </div>
                    <div class="ns-emg-role">{c.role}</div>
                </a>
                """
            )
        render_html(f'<div class="ns-emg-grid">{"".join(cards_html)}</div>')

        emg_c1, emg_c2 = st.columns([1.05, 1.0], gap="large")
        with emg_c1:
            report_text = build_emergency_report_text(latest_dict, node_id=snap["esp32_client_id"])
            st.caption("Teks Laporan Kejadian Siap Kirim (klik ikon Salin di pojok kanan kotak):")
            st.code(report_text, language=None)
            st.download_button(
                "Unduh Laporan Darurat (.txt)",
                data=report_text.encode("utf-8"),
                file_name="laporan_darurat_karhutla.txt",
                mime="text/plain",
                width="stretch",
            )

        with emg_c2:
            st.caption("Panduan Tindakan Cepat & P3K Lapangan:")
            checklist_html = "".join(
                f"<div style='margin-bottom:10px;font-size:0.87rem;line-height:1.5;'>"
                f"<strong style='color:#0F172A;'>{item['judul']}</strong><br/>"
                f"<span style='color:#475569;'>{item['isi']}</span></div>"
                for item in KARHUTLA_FIELD_CHECKLIST
            )
            render_html(
                f"<div style='background:#EFF6FF;border:1.5px solid #BFDBFE;border-radius:12px;padding:15px 17px;margin-bottom:8px;'>{checklist_html}</div>"
            )