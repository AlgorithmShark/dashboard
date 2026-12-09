"""Tampilan Chatbot AI (NVIDIA NIM) — Gaya Web Modern Serba Biru."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from src.config import EMERGENCY_CONTACTS, build_emergency_report_text
from src.database import fetch_latest_telemetry, fetch_recent_telemetry, get_telemetry_summary
from src.iot_client import IoTBridge
from src.llm_providers import (
    PROVIDERS,
    build_system_prompt,
    build_telemetry_context,
    fetch_provider_models,
    get_env_api_key,
    stream_chat_completion,
    test_provider_connection,
)
from src.styles import ICONS, render_html, render_page_header, status_pill

TELEMETRY_PROMPTS = [
    ("Analisis 10 Menit Terakhir", "Analisis deret data sensor terbaru, tren suhu, kelembapan, gas MQ-2, dan status AI saat ini."),
    ("Alasan Status Ini", "Jelaskan alasan model ML memprediksi label saat ini berdasarkan nilai sensor dan probabilitas kelas."),
    ("Saran Patroli & Eskalasi", "Evaluasi apakah kondisi saat ini aman untuk tim patroli atau perlu eskalasi pemadaman."),
]

EMERGENCY_PROMPTS = [
    ("Prosedur Kebakaran", "Jelaskan langkah darurat RACE dan penggunaan APAR (PASS) saat terjadi kebakaran hutan."),
    ("P3K Luka Bakar", "Bagaimana pertolongan pertama yang benar dan larangan pada luka bakar akibat api?"),
    ("Sesak Napas & Asap", "Apa tindakan P3K untuk korban yang menghirup asap pekat dan mengalami sesak napas?"),
    ("Korban Pingsan / RJP", "Langkah pertolongan pertama korban pingsan atau henti napas (RJP/CPR) di lokasi kebakaran."),
]


def _init_assistant_state() -> None:
    st.session_state.setdefault("ai_messages", [])
    st.session_state.setdefault("ai_provider_id", "nvidia")
    st.session_state.setdefault("ai_api_keys", {})
    st.session_state.setdefault("ai_base_urls", {})
    st.session_state.setdefault("ai_models", {})
    st.session_state.setdefault("ai_discovered_models", {})
    st.session_state.setdefault("ai_context_window", 15)
    st.session_state.setdefault("ai_auto_fallback", False)
    st.session_state.setdefault("ai_conn_feedback", None)
    st.session_state.setdefault("ai_sync_feedback", None)


def _format_recent_rows(df: pd.DataFrame) -> List[Dict[str, Any]]:
    if df.empty:
        return []
    rows: List[Dict[str, Any]] = []
    for r in df.itertuples(index=False):
        rows.append(
            {
                "timestamp": str(r.timestamp),
                "source": str(r.source),
                "temperature_c": round(float(r.temperature_c), 2),
                "humidity_pct": round(float(r.humidity_pct), 2),
                "gas_adc": round(float(r.gas_adc), 1),
                "predicted_label": str(r.predicted_label) if pd.notna(r.predicted_label) else None,
                "confidence": round(float(r.confidence), 4) if pd.notna(r.confidence) else None,
            }
        )
    return rows


def render_assistant_view(bridge: IoTBridge) -> None:
    _init_assistant_state()
    snap = bridge.get_snapshot()

    ctx_window = int(st.session_state["ai_context_window"])
    recent_df = fetch_recent_telemetry(limit=ctx_window)
    recent_rows = _format_recent_rows(recent_df)

    latest_dict = None
    if snap["latest"] is not None:
        lr = snap["latest"]
        pred = lr.prediction
        latest_dict = {
            "timestamp": lr.timestamp,
            "source": lr.source,
            "temperature_c": lr.temperature_c,
            "humidity_pct": lr.humidity_pct,
            "gas_adc": lr.gas_adc,
            "predicted_class": pred.class_id if pred else None,
            "predicted_label": pred.label if pred else None,
            "confidence": pred.confidence if pred else None,
            "probabilities": pred.probabilities if pred else {},
            "pred_command": pred.pred_command if pred else None,
        }
    else:
        latest_dict = fetch_latest_telemetry()

    history_summary = get_telemetry_summary(limit=100)
    context_payload = build_telemetry_context(
        latest_reading=latest_dict,
        recent_readings=recent_rows,
        history_summary=history_summary,
        model_meta=snap["model_meta"],
        connection_info=snap,
    )
    system_prompt = build_system_prompt(context_payload)

    active_pid = st.session_state["ai_provider_id"]
    if active_pid not in PROVIDERS:
        active_pid = "nvidia"
        st.session_state["ai_provider_id"] = active_pid
    active_spec = PROVIDERS[active_pid]

    data_count_pill = status_pill(
        f"{len(recent_rows)} sampel konteks",
        "#2563EB" if recent_rows else "#94A3B8",
        mono=True,
    )
    render_page_header(
        title="Asisten AI (NVIDIA NIM)",
        subtitle="Copilot analisis sensor real-time, saran keselamatan Karhutla, dan panduan P3K darurat",
        pills_html=f"{status_pill(active_spec.name, '#2563EB')}{data_count_pill}",
    )

    col_cfg, col_chat = st.columns([0.92, 1.98], gap="large")

    # ---------------- PANEL PENGATURAN NVIDIA NIM ----------------
    with col_cfg:
        with st.container(border=True):
            render_html(
                f"""
                <div class="ns-panel-head">
                    <span class="ns-panel-title">Pengaturan AI</span>
                    <span class="ns-panel-meta">{active_spec.name}</span>
                </div>
                """
            )

            provider_ids = list(PROVIDERS.keys())
            selected_pid = st.selectbox(
                "Penyedia LLM",
                options=provider_ids,
                format_func=lambda pid: PROVIDERS[pid].name,
                index=provider_ids.index(active_pid),
                key="ai_provider_select",
            )
            st.session_state["ai_provider_id"] = selected_pid
            spec = PROVIDERS[selected_pid]
            st.caption(spec.note)

            saved_base = st.session_state["ai_base_urls"].get(selected_pid, spec.default_base_url)
            base_url = saved_base
            if selected_pid in ("ollama", "custom"):
                base_url = st.text_input("Base URL", value=saved_base, key=f"base_url_{selected_pid}")
                st.session_state["ai_base_urls"][selected_pid] = base_url
            elif selected_pid != "offline":
                with st.expander("Endpoint lanjutan"):
                    base_url = st.text_input("Base URL", value=saved_base, key=f"base_url_{selected_pid}")
                    st.session_state["ai_base_urls"][selected_pid] = base_url

            env_key = get_env_api_key(selected_pid)
            session_key = ""
            if spec.requires_api_key or selected_pid == "custom":
                key_label = "API Key (opsional)" if not spec.requires_api_key else "API Key"
                session_key = st.text_input(
                    key_label,
                    value=st.session_state["ai_api_keys"].get(selected_pid, ""),
                    type="password",
                    key=f"api_key_input_{selected_pid}",
                    placeholder=f"Set {spec.env_key} di .env atau tempel nvapi-..." if spec.env_key else "Opsional",
                )
                st.session_state["ai_api_keys"][selected_pid] = session_key
                if env_key and not session_key:
                    st.info(f"Kunci aktif aman dari .env ({spec.env_key})")

            discovered = st.session_state["ai_discovered_models"].get(selected_pid, [])
            model_options = discovered if discovered else list(spec.default_models)
            saved_model = st.session_state["ai_models"].get(selected_pid, model_options[0])

            if selected_pid == "offline":
                active_model = model_options[0]
            else:
                preset_choice = st.selectbox(
                    "Model",
                    options=model_options + ["Tulis ID model manual..."],
                    index=model_options.index(saved_model) if saved_model in model_options else 0,
                    key=f"model_preset_{selected_pid}",
                )
                if preset_choice == "Tulis ID model manual...":
                    active_model = st.text_input(
                        "ID Model",
                        value=saved_model,
                        key=f"model_custom_{selected_pid}",
                        placeholder="Contoh: meta/llama-3.3-70b-instruct",
                    )
                else:
                    active_model = preset_choice
            st.session_state["ai_models"][selected_pid] = active_model

            if selected_pid != "offline":
                if st.button("Sinkronkan Model dari API", width="stretch"):
                    with st.spinner(f"Memuat model {spec.name}..."):
                        ok_m, found_models, sync_msg = fetch_provider_models(
                            selected_pid,
                            api_key=session_key,
                            base_url=base_url,
                        )
                        if ok_m and found_models:
                            st.session_state["ai_discovered_models"][selected_pid] = found_models
                        st.session_state["ai_sync_feedback"] = (ok_m, sync_msg)
                        st.rerun()

                if st.session_state["ai_sync_feedback"] is not None:
                    ok_s, msg_s = st.session_state["ai_sync_feedback"]
                    st.caption(msg_s if ok_s else f"Info: {msg_s}")

            st.session_state["ai_context_window"] = st.select_slider(
                "Sampel terakhir ke konteks",
                options=[5, 10, 15, 25, 40],
                value=ctx_window,
            )
            temperature = st.slider("Kreativitas (Temperature)", 0.0, 0.8, 0.2, 0.05) if selected_pid != "offline" else 0.0
            st.session_state["ai_auto_fallback"] = st.checkbox(
                "Cadangan offline otomatis jika internet putus",
                value=bool(st.session_state["ai_auto_fallback"]),
            )

            btn_test, btn_clear = st.columns(2)
            with btn_test:
                if st.button("Uji Koneksi", type="primary", width="stretch"):
                    with st.spinner(f"Menguji {spec.name}..."):
                        ok, msg = test_provider_connection(
                            provider_id=selected_pid,
                            model=active_model,
                            api_key=session_key,
                            base_url=base_url,
                        )
                        st.session_state["ai_conn_feedback"] = (ok, msg)
            with btn_clear:
                if st.button("Bersihkan Chat", width="stretch"):
                    st.session_state["ai_messages"] = []
                    st.rerun()

            if st.session_state["ai_conn_feedback"] is not None:
                ok, msg = st.session_state["ai_conn_feedback"]
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

        render_html(
            """
            <div class="ns-disclaimer">
                <strong>Catatan:</strong> Rekomendasi LLM bersifat pendukung keputusan dan bukan pengganti sistem keselamatan resmi atau layanan medis darurat.
            </div>
            """
        )

    # ---------------- PANEL CHATBOT KONTEKSTUAL ALA INKWISE ----------------
    with col_chat:
        if latest_dict:
            lbl = latest_dict.get("predicted_label") or "—"
            conf = f"{latest_dict['confidence'] * 100:.1f}%" if latest_dict.get("confidence") is not None else "—"
            render_html(
                f"""
                <div style="background:#FFFFFF;border-left:4px solid #2563EB;border-radius:14px;padding:13px 18px;margin-bottom:14px;box-shadow:0 4px 20px rgba(37,99,235,0.045);">
                    <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;font-size:0.88rem;">
                        <span style="color:#1D4ED8;font-weight:700;">Konteks Sensor Terhubung ({len(recent_rows)} sampel)</span>
                        <span style="font-family:var(--font-mono);color:#0F172A;font-size:0.82rem;font-weight:600;">
                            Suhu: {latest_dict['temperature_c']:.1f}°C · Lembap: {latest_dict['humidity_pct']:.0f}% · Gas: {int(round(latest_dict['gas_adc']))} ADC · {lbl} ({conf})
                        </span>
                    </div>
                </div>
                """
            )
        else:
            render_html(
                """
                <div style="background:#FFFFFF;border-left:4px solid #60A5FA;border-radius:14px;padding:13px 18px;margin-bottom:14px;box-shadow:0 4px 20px rgba(37,99,235,0.045);">
                    <div style="font-size:0.88rem;font-weight:600;color:#334155;">
                        Belum ada data sensor masuk. Hubungkan ESP32 atau jalankan Simulasi di halaman Pemantauan agar AI membaca data langsung.
                    </div>
                </div>
                """
            )

        queued_prompt = None
        st.markdown('<div style="font-size:0.83rem;font-weight:700;color:#1D4ED8;margin-bottom:6px;">Pertanyaan Cepat Analisis Sensor:</div>', unsafe_allow_html=True)
        tp_cols = st.columns(len(TELEMETRY_PROMPTS))
        for idx, (label, prompt) in enumerate(TELEMETRY_PROMPTS):
            with tp_cols[idx]:
                if st.button(label, key=f"tp_btn_{idx}", type="primary" if idx == 0 else "secondary", width="stretch"):
                    queued_prompt = prompt

        st.markdown('<div style="font-size:0.83rem;font-weight:700;color:#334155;margin-top:8px;margin-bottom:6px;">Pertanyaan Cepat Darurat &amp; P3K:</div>', unsafe_allow_html=True)
        ep_cols = st.columns(len(EMERGENCY_PROMPTS))
        for idx, (label, prompt) in enumerate(EMERGENCY_PROMPTS):
            with ep_cols[idx]:
                if st.button(label, key=f"ep_btn_{idx}", width="stretch"):
                    queued_prompt = prompt

        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

        chat_box = st.container(height=420, border=True)
        with chat_box:
            if not st.session_state["ai_messages"]:
                render_html(
                    """
                    <div class="ns-empty-state">
                        <div class="ns-empty-title">Chatbot NVIDIA NIM · Asisten Cerdas</div>
                        <div class="ns-empty-body">
                            Klik salah satu tombol cepat di atas atau ketik pertanyaan Anda di kotak bawah.
                            Setiap pesan otomatis membawa pembacaan sensor terkini, tren 10 menit terakhir, dan status prediksi model <code>.joblib</code> ke NVIDIA NIM.
                        </div>
                    </div>
                    """
                )
            else:
                for msg in st.session_state["ai_messages"]:
                    role = msg["role"]
                    with st.chat_message("user" if role == "user" else "assistant"):
                        meta_txt = msg.get("meta", "")
                        if meta_txt:
                            st.caption(meta_txt)
                        st.markdown(msg["content"])

        user_input = st.chat_input("Ketik pertanyaan Anda di sini (contoh: Bagaimana kondisi sensor sekarang?)...")
        prompt_to_send = queued_prompt or user_input

        if prompt_to_send:
            now_lbl = datetime.now().strftime("%H:%M:%S")
            st.session_state["ai_messages"].append(
                {"role": "user", "content": prompt_to_send, "meta": f"Anda · {now_lbl}"}
            )
            history_for_api = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state["ai_messages"][-10:]
            ]
            with chat_box:
                with st.chat_message("user"):
                    st.caption(f"Anda · {now_lbl}")
                    st.markdown(prompt_to_send)

                with st.chat_message("assistant"):
                    bot_meta = f"{spec.name} · {active_model} · {now_lbl}"
                    st.caption(bot_meta)
                    reply = st.write_stream(
                        stream_chat_completion(
                            provider_id=selected_pid,
                            model=active_model,
                            messages=history_for_api,
                            system_prompt=system_prompt,
                            context_payload=context_payload,
                            api_key=session_key,
                            base_url=base_url,
                            temperature=float(temperature),
                            auto_fallback_offline=bool(st.session_state["ai_auto_fallback"]),
                        )
                    )
            st.session_state["ai_messages"].append(
                {
                    "role": "assistant",
                    "content": str(reply).strip(),
                    "meta": f"{spec.name} · {active_model} · {datetime.now().strftime('%H:%M:%S')}",
                }
            )

        emg_bar_html = "".join(
            f'<a href="tel:{c.number}" class="ns-emg-btn" '
            f'style="padding:10px 14px;flex-direction:row;align-items:center;gap:8px;">'
            f'{ICONS["phone"]}<span style="font-weight:700;color:#1E3A8A;">{c.title}</span>'
            f'<span class="ns-emg-num">{c.number}</span></a>'
            for c in EMERGENCY_CONTACTS[:4]
        )
        render_html(
            f'<div style="display:flex;flex-wrap:wrap;gap:10px;margin-top:12px;margin-bottom:10px;">{emg_bar_html}</div>'
        )

        with st.expander("Laporan Darurat Siap Kirim & Inspeksi Konteks AI", expanded=False):
            st.caption("Teks laporan siap salin untuk Damkar/Polisi/BPBD:")
            st.code(build_emergency_report_text(latest_dict, node_id=snap["esp32_client_id"]), language=None)
            st.caption(f"System Prompt & Konteks Telemetri Aktual ({len(recent_rows)} sampel terakhir):")
            st.code(system_prompt, language="text")