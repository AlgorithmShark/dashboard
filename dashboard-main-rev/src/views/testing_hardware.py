"""Tampilan Pengujian & Perangkat — Skenario Validasi Section H, Diagnostik MQTT/Serial, dan Pinout ESP32."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import ALERT_CLASSES, HARDWARE_COMPONENTS, HARDWARE_PINOUT
from src.database import clear_test_runs, fetch_test_runs, insert_test_run
from src.iot_client import IoTBridge
from src.ml_engine import predict_sample
from src.styles import render_html, render_page_header, status_pill

STANDARD_TEST_SCENARIOS = [
    {
        "name": "Uji Kondisi Normal Hutan",
        "temperature_c": 27.2,
        "humidity_pct": 75.0,
        "gas_adc": 350,
        "expected_class": 0,
    },
    {
        "name": "Uji Udara Kering & Asap Ringan",
        "temperature_c": 33.8,
        "humidity_pct": 49.0,
        "gas_adc": 1020,
        "expected_class": 1,
    },
    {
        "name": "Uji Asap Tebal (Potensi Api)",
        "temperature_c": 39.2,
        "humidity_pct": 33.0,
        "gas_adc": 2050,
        "expected_class": 2,
    },
    {
        "name": "Uji Titik Kebakaran Aktif",
        "temperature_c": 46.8,
        "humidity_pct": 20.0,
        "gas_adc": 3250,
        "expected_class": 3,
    },
]


def _runs_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    lines = [
        "| Waktu | Skenario Uji | Input Sensor | Target | Prediksi ML | Confidence | Aktuator Diharapkan | Hasil |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, row in df.iterrows():
        exp_name = ALERT_CLASSES[int(row["expected_class"])].name if row["expected_class"] in ALERT_CLASSES else str(row["expected_class"])
        status_txt = "Lulus" if int(row["passed"]) == 1 else "Tidak sesuai"
        lines.append(
            f"| {row['timestamp']} | {row['scenario_name']} | {row['input_summary']} | "
            f"{exp_name} | {row['predicted_label']} | {row['confidence'] * 100:.1f}% | "
            f"{row['actuator_expected']} | {status_txt} |"
        )
    return "\n".join(lines)


def render_testing_hardware_view(bridge: IoTBridge) -> None:
    snap = bridge.get_snapshot()
    pills = (
        status_pill(f"ESP32 ID: {snap['esp32_client_id']}", "#2563EB", mono=True)
        + status_pill(f"Broker: {snap['mqtt_host']}:{snap['mqtt_port']}", "#60A5FA", mono=True)
    )

    render_page_header(
        title="Uji & Perangkat",
        subtitle="Validasi Sensor → Model → Aktuator, diagnostik paket, dan pinout ESP32",
        pills_html=pills,
    )

    tab_test, tab_diag, tab_hw = st.tabs(
        ["Validasi", "Diagnostik", "Pinout ESP32"]
    )

    # ---------------- TAB 1: TESTING & VALIDATION ----------------
    with tab_test:
        with st.container(border=True):
            render_html(
                """
                <div class="ns-panel-head">
                    <span class="ns-panel-title">Skenario Uji Otomatis</span>
                    <span class="ns-panel-meta">4 kelas · ekspor CSV & Markdown</span>
                </div>
                <div style="font-size:0.82rem;color:#52525B;line-height:1.45;margin-bottom:10px;">
                    Uji respons model .joblib terhadap 4 kondisi sensor untuk tabel validasi laporan.
                </div>
                """
            )
            t_c1, t_c2, t_c3 = st.columns([1.2, 1.3, 1.0])
            with t_c1:
                run_all = st.button("Jalankan 4 skenario uji standar", type="primary", width="stretch")
            with t_c2:
                send_to_hw = st.checkbox(
                    "Kirim perintah PRED hasil uji ke ESP32 (MQTT/Serial)",
                    value=False,
                )
            with t_c3:
                if st.button("Hapus riwayat uji", width="stretch"):
                    clear_test_runs()
                    st.rerun()

            if run_all:
                if bridge.model_bundle is None:
                    st.warning("Model .joblib belum dimuat. Unggah file model Anda di halaman Model ML terlebih dahulu.")
                    st.stop()
                passed_count = 0
                for sc in STANDARD_TEST_SCENARIOS:
                    pred = predict_sample(
                        bridge.model_bundle,
                        sc["temperature_c"],
                        sc["humidity_pct"],
                        sc["gas_adc"],
                    )
                    exp_cls = sc["expected_class"]
                    exp_spec = ALERT_CLASSES[exp_cls]
                    is_pass = pred.class_id == exp_cls
                    if is_pass:
                        passed_count += 1
                    if send_to_hw:
                        bridge.publish_pred_command(pred.pred_command)

                    insert_test_run(
                        scenario_name=sc["name"],
                        input_summary=f"T={sc['temperature_c']}C, H={sc['humidity_pct']}%, Gas={sc['gas_adc']} ADC",
                        expected_class=exp_cls,
                        predicted_class=pred.class_id,
                        predicted_label=pred.label,
                        confidence=pred.confidence,
                        actuator_expected=f"{exp_spec.pred_command} ({exp_spec.led_state}, Buzzer {exp_spec.buzzer_state})",
                        passed=is_pass,
                        notes=f"Model {pred.algorithm} ({pred.model_filename})",
                    )
                st.success(f"Pengujian selesai: {passed_count}/{len(STANDARD_TEST_SCENARIOS)} skenario lulus.")
                st.rerun()

        runs_df = fetch_test_runs(limit=50)
        if runs_df.empty:
            render_html(
                """
                <div class="ns-empty-state">
                    <div class="ns-empty-title">Belum ada catatan pengujian</div>
                    <div class="ns-empty-body">
                        Tekan Jalankan 4 skenario uji standar di atas untuk menghasilkan tabel validasi model dan respons aktuator.
                    </div>
                </div>
                """
            )
        else:
            with st.container(border=True):
                st.markdown(
                    '<div class="ns-panel-head"><span class="ns-panel-title">Tabel Hasil Pengujian</span></div>',
                    unsafe_allow_html=True,
                )
                view_df = runs_df.copy()
                view_df["expected_name"] = view_df["expected_class"].map(lambda c: ALERT_CLASSES[int(c)].name if int(c) in ALERT_CLASSES else str(c))
                view_df["confidence_fmt"] = view_df["confidence"].map(lambda v: f"{v * 100:.1f}%")
                view_df["status_fmt"] = view_df["passed"].map(lambda p: "Lulus" if int(p) == 1 else "Tidak sesuai")
                display = view_df[
                    ["timestamp", "scenario_name", "input_summary", "expected_name", "predicted_label", "confidence_fmt", "actuator_expected", "status_fmt"]
                ]
                display.columns = ["Waktu", "Skenario", "Input Sensor", "Target", "Prediksi ML", "Confidence", "Aktuator", "Hasil"]
                st.dataframe(display, width="stretch", hide_index=True)

                ex1, ex2 = st.columns(2)
                with ex1:
                    st.download_button(
                        "Unduh tabel uji (CSV)",
                        data=display.to_csv(index=False).encode("utf-8"),
                        file_name="hasil_pengujian_navya_satya.csv",
                        mime="text/csv",
                        width="stretch",
                    )
                with ex2:
                    md_table = _runs_to_markdown(runs_df)
                    st.download_button(
                        "Unduh tabel uji (Markdown untuk laporan)",
                        data=md_table.encode("utf-8"),
                        file_name="hasil_pengujian_navya_satya.md",
                        mime="text/markdown",
                        width="stretch",
                    )

    # ---------------- TAB 2: DIAGNOSTIK AKTUATOR & LOG PAKET ----------------
    with tab_diag:
        d_left, d_right = st.columns([1.0, 1.3], gap="large")
        with d_left:
            with st.container(border=True):
                render_html(
                    """
                    <div class="ns-panel-head">
                        <span class="ns-panel-title">Uji Aktuator Manual</span>
                        <span class="ns-panel-meta">MQTT pred / Serial</span>
                    </div>
                    <div style="font-size:0.82rem;color:#52525B;line-height:1.45;margin-bottom:10px;">
                        Khusus pengecekan fisik LED, buzzer, dan OLED pada ESP32.
                    </div>
                    """
                )
                btn_grid = [st.columns(2), st.columns(2)]
                for cid in [0, 1, 2, 3]:
                    spec = ALERT_CLASSES[cid]
                    with btn_grid[cid // 2][cid % 2]:
                        if st.button(
                            f"{spec.pred_command} · {spec.name}",
                            key=f"manual_pred_{cid}",
                            width="stretch",
                            help=f"{spec.led_state}, Buzzer {spec.buzzer_state}",
                        ):
                            ok, msg = bridge.publish_pred_command(spec.pred_command)
                            if ok:
                                st.success(msg)
                            else:
                                st.warning(msg)
                st.caption("Hover pada tombol untuk melihat respons LED dan Buzzer tiap perintah")

            render_html(
                f"""
                <div class="ns-panel">
                    <div class="ns-panel-head">
                        <span class="ns-panel-title">Parameter Komunikasi Aktif</span>
                    </div>
                    <div style="font-family:var(--font-mono);font-size:0.76rem;color:#52525B;line-height:1.75;">
                        <div>MQTT_HOST: <span style="color:#18181B;">{snap['mqtt_host']}:{snap['mqtt_port']}</span></div>
                        <div>ESP32_ID: <span style="color:#18181B;">{snap['esp32_client_id']}</span></div>
                        <div>DASH_ID: <span style="color:#18181B;">{snap['dashboard_client_id']}</span></div>
                        <div>TOPIC_DATA: <span style="color:#18181B;">{snap['mqtt_topic_data']}</span></div>
                        <div>TOPIC_PRED: <span style="color:#18181B;">{snap['mqtt_topic_pred']}</span></div>
                        <div>SERIAL: <span style="color:#18181B;">{snap['serial_status']} ({snap['serial_baud']} baud)</span></div>
                    </div>
                </div>
                """
            )

        with d_right:
            with st.container(border=True):
                render_html(
                    """
                    <div class="ns-panel-head">
                        <span class="ns-panel-title">Log Paket RX / TX Real-Time</span>
                        <span class="ns-panel-meta">40 frame terakhir</span>
                    </div>
                    """
                )
                events = snap["packet_log"]
                if not events:
                    st.caption("Belum ada lalu lintas paket MQTT, Serial, atau Simulasi pada sesi ini")
                else:
                    pkt_rows = "".join(
                        f"<tr>"
                        f"<td class='ns-mono'>{e.timestamp}</td>"
                        f"<td class='ns-mono'>{e.direction}</td>"
                        f"<td class='ns-mono'>{e.transport}</td>"
                        f"<td class='ns-mono' style='white-space:normal;word-break:break-word;color:#18181B;'>{e.payload}</td>"
                        f"</tr>"
                        for e in events[:25]
                    )
                    render_html(
                        f"""
                        <div class="ns-table-wrap" style="max-height:380px;overflow-y:auto;">
                            <table class="ns-table">
                                <thead><tr><th>Waktu</th><th>Arah</th><th>Kanal</th><th>Payload</th></tr></thead>
                                <tbody>{pkt_rows}</tbody>
                            </table>
                        </div>
                        """
                    )

    # ---------------- TAB 3: REFERENSI HARDWARE & PINOUT ----------------
    with tab_hw:
        hw_c1, hw_c2 = st.columns([1.0, 1.0], gap="large")
        with hw_c1:
            comp_rows = "".join(
                f"<tr><td>{c['komponen']}</td><td class='ns-num'>{c['qty']}</td><td>{c['fungsi']}</td></tr>"
                for c in HARDWARE_COMPONENTS
            )
            render_html(
                f"""
                <div class="ns-panel">
                    <div class="ns-panel-head">
                        <span class="ns-panel-title">Daftar Komponen Navya Satya</span>
                        <span class="ns-panel-meta">{len(HARDWARE_COMPONENTS)} item</span>
                    </div>
                    <div class="ns-table-wrap">
                        <table class="ns-table">
                            <thead><tr><th>Komponen</th><th style="text-align:right;">Qty</th><th>Fungsi</th></tr></thead>
                            <tbody>{comp_rows}</tbody>
                        </table>
                    </div>
                </div>
                """
            )

        with hw_c2:
            pin_rows = "".join(
                f"<tr><td>{p['komponen']}</td><td class='ns-mono'>{p['pin']}</td><td>{p['keterangan']}</td></tr>"
                for p in HARDWARE_PINOUT
            )
            render_html(
                f"""
                <div class="ns-panel">
                    <div class="ns-panel-head">
                        <span class="ns-panel-title">Pemetaan Pin ESP32 Dev Module</span>
                        <span class="ns-panel-meta">3.3V logic</span>
                    </div>
                    <div class="ns-table-wrap">
                        <table class="ns-table">
                            <thead><tr><th>Komponen</th><th>Pin ESP32</th><th>Keterangan</th></tr></thead>
                            <tbody>{pin_rows}</tbody>
                        </table>
                    </div>
                </div>
                """
            )

        act_trs = []
        for cid in [0, 1, 2, 3]:
            spec = ALERT_CLASSES[cid]
            act_trs.append(
                f"<tr>"
                f"<td class='ns-mono'>{cid}</td>"
                f"<td class='ns-mono'>{spec.pred_command}</td>"
                f"<td style='white-space:nowrap;'><span class='ns-dot' style='background:{spec.color};margin-right:6px;'></span>{spec.name}</td>"
                f"<td>{spec.led_state}</td>"
                f"<td>{spec.buzzer_state}</td>"
                f"<td>{spec.recommended_action}</td>"
                f"</tr>"
            )
        act_trs.append(
            "<tr>"
            "<td class='ns-mono'>—</td>"
            "<td class='ns-mono'>Timeout &gt;10s</td>"
            "<td style='white-space:nowrap;'><span class='ns-dot' style='background:#52525B;margin-right:6px;'></span>Menunggu</td>"
            "<td>Semua LED mati</td>"
            "<td>Mati</td>"
            "<td>Periksa koneksi Wi-Fi, broker HiveMQ, atau kabel USB Serial ESP32</td>"
            "</tr>"
        )
        render_html(
            f"""
            <div class="ns-panel">
                <div class="ns-panel-head">
                    <span class="ns-panel-title">Matriks Respons Aktuator per Kelas Prediksi</span>
                    <span class="ns-panel-meta">4 kelas + status timeout</span>
                </div>
                <div class="ns-table-wrap">
                    <table class="ns-table">
                        <thead>
                            <tr>
                                <th>Kelas</th>
                                <th>Perintah</th>
                                <th>Status</th>
                                <th>LED Indikator</th>
                                <th>Buzzer</th>
                                <th>Tindakan Operasional</th>
                            </tr>
                        </thead>
                        <tbody>{"".join(act_trs)}</tbody>
                    </table>
                </div>
            </div>
            """
        )
