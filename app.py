"""Navya Satya — Dashboard Pemantauan & Deteksi Dini Kebakaran Hutan (Karhutla).

Samsung Innovation Campus Batch 8 · Selection Phase 3 (IoT + Scikit-learn + NVIDIA NIM).
"""

from __future__ import annotations

import streamlit as st

from src.config import (
    ALERT_CLASSES,
    DEFAULT_MQTT_HOST,
    DEFAULT_MQTT_PORT,
    DEFAULT_MQTT_TOPIC_DATA,
    DEFAULT_MQTT_TOPIC_PRED,
    DEFAULT_SERIAL_BAUD,
)
from src.database import clear_telemetry
from src.iot_client import IoTBridge, SERIAL_AVAILABLE, list_serial_ports
from src.styles import BRAND_MARK_SVG, ICONS, inject_global_styles, render_html
from src.views.assistant import render_assistant_view
from src.views.model_ml import render_model_ml_view
from src.views.monitor import render_monitor_view
from src.views.testing_hardware import render_testing_hardware_view

st.set_page_config(
    page_title="Navya Satya · Pemantauan Karhutla",
    layout="wide",
    initial_sidebar_state="auto",
)


@st.cache_resource
def get_iot_bridge() -> IoTBridge:
    return IoTBridge()


def _render_sidebar(bridge: IoTBridge) -> tuple[str, str, bool]:
    snap = bridge.get_snapshot()

    with st.sidebar:
        render_html(
            f"""
            <div class="ns-brand">
                {BRAND_MARK_SVG}
                <div>
                    <div class="ns-brand-title">Navya Satya</div>
                    <div class="ns-brand-sub">Karhutla IoT · AI Workspace</div>
                </div>
            </div>
            """
        )

        if "active_page" not in st.session_state:
            st.session_state["active_page"] = "Pemantauan"

        nav_pages = ["Pemantauan", "Model ML", "Asisten AI", "Uji & Perangkat"]
        with st.container(key="ns_nav"):
            for nav_item in nav_pages:
                is_active = st.session_state["active_page"] == nav_item
                if st.button(
                    nav_item,
                    key=f"nav_btn_{nav_item}",
                    type="primary" if is_active else "secondary",
                    width="stretch",
                ):
                    st.session_state["active_page"] = nav_item
                    st.rerun()
        page = st.session_state["active_page"]

        latest = snap["latest"]
        if latest and latest.prediction and not snap["is_waiting"] and latest.prediction.class_id >= 1:
            spec = ALERT_CLASSES[latest.prediction.class_id]
            render_html(
                f"""
                <div style="background:#EFF6FF;border:1px solid #BFDBFE;border-radius:12px;padding:11px 13px;margin-top:12px;">
                    <div style="font-size:0.84rem;font-weight:700;color:#1D4ED8;display:flex;align-items:center;gap:6px;">
                        <span class="ns-dot" style="background:#2563EB;"></span>
                        STATUS: {spec.short_code}
                    </div>
                    <div style="font-size:0.79rem;font-weight:600;color:#0F172A;margin-top:4px;">
                        Suhu {latest.temperature_c:.1f}°C · Gas {int(round(latest.gas_adc))} ADC
                    </div>
                    <a href="tel:113" style="display:inline-flex;align-items:center;gap:6px;margin-top:8px;font-size:0.81rem;font-weight:700;color:#2563EB;text-decoration:none;">
                        {ICONS['phone']} Hubungi Damkar (113)
                    </a>
                </div>
                """
            )

        st.markdown(
            '<div style="font-size:0.82rem;font-weight:700;color:#475569;margin:18px 0 6px 2px;">Sumber Koneksi Sensor</div>',
            unsafe_allow_html=True,
        )
        source_mode = st.selectbox(
            "Mode koneksi",
            options=["MQTT Live", "USB Serial", "Simulasi"],
            index=0 if (snap["mqtt_connected"] or snap["mqtt_status"] == "Menghubungkan...") else (1 if snap["serial_connected"] else 2),
            label_visibility="collapsed",
            key="sidebar_source_mode",
        )

        if source_mode == "MQTT Live":
            with st.expander("Pengaturan MQTT", expanded=not snap["mqtt_connected"]):
                host = st.text_input("Broker", value=snap["mqtt_host"] or DEFAULT_MQTT_HOST)
                port_raw = st.text_input("Port", value=str(snap["mqtt_port"] or DEFAULT_MQTT_PORT))
                try:
                    port = int(port_raw.strip())
                except ValueError:
                    port = DEFAULT_MQTT_PORT
                topic_data = st.text_input("Topic Data", value=snap["mqtt_topic_data"] or DEFAULT_MQTT_TOPIC_DATA)
                topic_pred = st.text_input("Topic Prediksi", value=snap["mqtt_topic_pred"] or DEFAULT_MQTT_TOPIC_PRED)
                if "mqtt_auto_pub" not in st.session_state:
                    st.session_state["mqtt_auto_pub"] = True
                auto_pub = st.checkbox("Auto-kirim PRED ke ESP32", key="mqtt_auto_pub")
                bridge.auto_publish_pred = bool(auto_pub)

                if not snap["mqtt_connected"]:
                    if st.button("Hubungkan MQTT", type="primary", width="stretch"):
                        ok, msg = bridge.connect_mqtt(
                            host=host,
                            port=port,
                            topic_data=topic_data,
                            topic_pred=topic_pred,
                            auto_publish_pred=bool(auto_pub),
                        )
                        if not ok:
                            st.error(msg)
                        st.rerun()
                else:
                    if st.button("Putuskan MQTT", width="stretch"):
                        bridge.disconnect_mqtt()
                        st.rerun()

            if snap["mqtt_error"]:
                st.caption(f"Kendala MQTT: {snap['mqtt_error']}")

        elif source_mode == "USB Serial":
            if not SERIAL_AVAILABLE:
                st.caption("pyserial belum terpasang pada environment ini.")
            else:
                ports = list_serial_ports()
                port_choices = [p["device"] for p in ports]
                with st.expander("Pengaturan USB Serial", expanded=not snap["serial_connected"]):
                    if not port_choices:
                        st.caption("Tidak ada port COM terdeteksi. Hubungkan kabel USB ESP32 lalu muat ulang.")
                    else:
                        chosen_port = st.selectbox("Port COM", options=port_choices)
                        baud = st.number_input("Baud rate", value=DEFAULT_SERIAL_BAUD, step=9600)
                        if not snap["serial_connected"]:
                            if st.button("Buka Serial", type="primary", width="stretch"):
                                ok, msg = bridge.connect_serial(chosen_port, int(baud))
                                if not ok:
                                    st.error(msg)
                                st.rerun()
                        else:
                            if st.button("Tutup Serial", width="stretch"):
                                bridge.disconnect_serial()
                                st.rerun()
                if snap["serial_error"]:
                    st.caption(f"Kendala Serial: {snap['serial_error']}")

        mqtt_dot = "#2563EB" if snap["mqtt_connected"] else "#94A3B8"
        ser_dot = "#2563EB" if snap["serial_connected"] else "#94A3B8"
        render_html(
            f"""
            <div class="ns-side-box">
                <div class="ns-side-row">
                    <span>MQTT</span>
                    <span class="ns-side-val"><span class="ns-dot" style="background:{mqtt_dot};margin-right:6px;"></span>{snap['mqtt_status']}</span>
                </div>
                <div class="ns-side-row">
                    <span>Serial</span>
                    <span class="ns-side-val"><span class="ns-dot" style="background:{ser_dot};margin-right:6px;"></span>{snap['serial_status']}</span>
                </div>
                <div class="ns-side-row">
                    <span>Kirim PRED</span>
                    <span class="ns-side-val">{snap['last_pred_command'] or '—'} (TX {snap['tx_count']})</span>
                </div>
            </div>
            """
        )

        auto_refresh = st.toggle(
            "Auto-refresh 2 detik",
            value=True,
            help="Muat ulang pembacaan sensor tiap 2 detik.",
        )

        with st.expander("Utilitas"):
            if st.button("Hapus riwayat SQLite", width="stretch"):
                clear_telemetry()
                st.rerun()

    return page, source_mode, auto_refresh


def main() -> None:
    inject_global_styles()
    bridge = get_iot_bridge()
    page, source_mode, auto_refresh = _render_sidebar(bridge)

    if page == "Pemantauan":
        if auto_refresh:
            @st.fragment(run_every="2s")
            def _live_monitor_fragment() -> None:
                render_monitor_view(bridge, source_mode)

            _live_monitor_fragment()
        else:
            render_monitor_view(bridge, source_mode)

    elif page == "Model ML":
        render_model_ml_view(bridge)

    elif page == "Asisten AI":
        render_assistant_view(bridge)

    elif page == "Uji & Perangkat":
        render_testing_hardware_view(bridge)


if __name__ == "__main__":
    main()