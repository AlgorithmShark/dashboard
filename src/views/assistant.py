"""Tampilan Chatbot AI Multi-Provider dengan pengiriman deret data sensor terbaru & analisis kontekstual."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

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
from src.styles import render_html, render_page_header, status_pill

QUICK_PROMPTS = [
    ("Analisis data terakhir", "Analisis deret data sensor terakhir, jelaskan tren suhu, kelembapan, dan gas MQ-2, serta berikan saran tindakan."),
    ("Alasan status ML", "Mengapa model memprediksi status saat ini berdasarkan data sensor terbaru?"),
    ("Cek potensi asap/api", "Apakah pola pembacaan MQ-2, suhu, dan kelembapan terakhir menunjukkan indikasi asap atau risiko karhutla?"),
    ("Saran tindakan lapangan", "Apa langkah verifikasi dan pencegahan lapangan yang paling tepat untuk kondisi saat ini?"),
]


def _init_assistant_state() -> None:
    st.session_state.setdefault("ai_messages", [])
    st.session_state.setdefault("ai_provider_id", "opencode")
    st.session_state.setdefault("ai_api_keys", {})
    st.session_state.setdefault("ai_base_urls", {})
    st.session_state.setdefault("ai_models", {})
    st.session_state.setdefault("ai_discovered_models", {})
    st.session_state.setdefault("ai_context_window", 10)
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

    data_count_pill = status_pill(f"{len(recent_rows)} data terakhir dikirim", "#1F5A43" if recent_rows else "#71717A", mono=True)
    render_page_header(
        title="Asisten AI",
        subtitle="Chatbot analisis data sensor terbaru dan saran penanganan karhutla",
        pills_html=f"{status_pill(active_spec.name)}{data_count_pill}",
    )

    col_cfg, col_chat = st.columns([0.92, 1.95], gap="large")

    # ---------------- PANEL KONFIGURASI PROVIDER ----------------
    with col_cfg:
        with st.container(border=True):
            render_html(
                f"""
                <div class="ns-panel-head">
                    <span class="ns-panel-title">Provider LLM</span>
                    <span class="ns-panel-meta">{len(PROVIDERS)} opsi</span>
                </div>
                """
            )

            provider_ids = list(PROVIDERS.keys())
            selected_pid = st.selectbox(
                "Penyedia",
                options=provider_ids,
                format_func=lambda pid: PROVIDERS[pid].name,
                index=provider_ids.index(active_pid),
                key="ai_provider_select",
            )
            st.session_state["ai_provider_id"] = selected_pid
            spec = PROVIDERS[selected_pid]
            st.caption(spec.note)

            saved_base = st.session_state["ai_base_urls"].get(selected_pid, spec.default_base_url)
            if selected_pid in ("ollama", "custom"):
                base_url = st.text_input("Base URL", value=saved_base, key=f"base_url_{selected_pid}")
                st.session_state["ai_base_urls"][selected_pid] = base_url
            else:
                with st.expander("Endpoint lanjutan"):
                    base_url = st.text_input("Base URL", value=saved_base, key=f"base_url_{selected_pid}")
                    st.session_state["ai_base_urls"][selected_pid] = base_url

            env_key = get_env_api_key(selected_pid)
            if spec.requires_api_key or selected_pid in ("custom", "opencode"):
                key_label = "API Key (opsional)" if not spec.requires_api_key else "API Key"
                session_key = st.text_input(
                    key_label,
                    value=st.session_state["ai_api_keys"].get(selected_pid, ""),
                    type="password",
                    key=f"api_key_input_{selected_pid}",
                    placeholder=f"Atau set {spec.env_key} di .env" if spec.env_key else "Opsional",
                )
                st.session_state["ai_api_keys"][selected_pid] = session_key
                if env_key and not session_key:
                    st.caption(f"Aktif dari .env ({spec.env_key})")
            else:
                session_key = ""

            discovered = st.session_state["ai_discovered_models"].get(selected_pid, [])
            model_options = discovered if discovered else list(spec.default_models)
            saved_model = st.session_state["ai_models"].get(selected_pid, model_options[0])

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

            if st.button("Sinkronkan model dari API", width="stretch"):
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
                "Jumlah data terakhir ke AI",
                options=[5, 10, 15, 25, 40],
                value=ctx_window,
            )
            temperature = st.slider("Temperatur", 0.0, 0.8, 0.2, 0.05)

            btn_test, btn_clear = st.columns(2)
            with btn_test:
                if st.button("Uji koneksi", type="primary", width="stretch"):
                    with st.spinner(f"Menguji {spec.name}..."):
                        ok, msg = test_provider_connection(
                            provider_id=selected_pid,
                            model=active_model,
                            api_key=session_key,
                            base_url=base_url,
                        )
                        st.session_state["ai_conn_feedback"] = (ok, msg)
            with btn_clear:
                if st.button("Reset chat", width="stretch"):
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
                Saran AI hanya pendukung keputusan, bukan pengganti prosedur keselamatan darurat.
            </div>
            """
        )

    # ---------------- PANEL CHATBOT KONTEKSTUAL ----------------
    with col_chat:
        # Bar ringkas snapshot data yang otomatis dikirim ke chatbot
        if latest_dict:
            lbl = latest_dict.get("predicted_label") or "—"
            conf = f"{latest_dict['confidence'] * 100:.0f}%" if latest_dict.get("confidence") is not None else "—"
            render_html(
                f"""
                <div class="ns-panel" style="padding:12px 16px;margin-bottom:12px;">
                    <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;font-size:0.8rem;">
                        <span style="color:#52525B;font-weight:500;">Konteks aktif ke chatbot</span>
                        <span style="font-family:var(--font-mono);color:#18181B;font-size:0.76rem;">
                            T: {latest_dict['temperature_c']:.1f}°C · H: {latest_dict['humidity_pct']:.0f}% · Gas: {int(round(latest_dict['gas_adc']))} ADC · Status: {lbl} ({conf}) · {len(recent_rows)} sampel terakhir
                        </span>
                    </div>
                </div>
                """
            )
        else:
            render_html(
                """
                <div class="ns-panel" style="padding:12px 16px;margin-bottom:12px;">
                    <div style="font-size:0.8rem;color:#52525B;">
                        Konteks aktif: belum ada data sensor masuk. Hubungkan MQTT/Serial atau jalankan Simulasi terlebih dahulu.
                    </div>
                </div>
                """
            )

        qp_rows = [st.columns(2), st.columns(2)]
        queued_prompt = None
        for idx, (btn_label, full_prompt) in enumerate(QUICK_PROMPTS):
            with qp_rows[idx // 2][idx % 2]:
                if st.button(
                    btn_label,
                    key=f"quick_prompt_{idx}",
                    type="primary" if idx == 0 else "secondary",
                    width="stretch",
                ):
                    queued_prompt = full_prompt

        st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
        chat_box = st.container(height=390, border=True)
        with chat_box:
            if not st.session_state["ai_messages"]:
                render_html(
                    """
                    <div class="ns-empty-state" style="border:none;padding:10px 4px;">
                        <div class="ns-empty-title">Chatbot Analisis Karhutla</div>
                        <div class="ns-empty-body">
                            Setiap pesan otomatis menyertakan data sensor terbaru, deret pembacaan terakhir, tren perubahan,
                            dan hasil prediksi model .joblib untuk dianalisis sesuai pertanyaan Anda.
                        </div>
                    </div>
                    """
                )
            else:
                for msg in st.session_state["ai_messages"]:
                    is_user = msg["role"] == "user"
                    role_label = "Anda" if is_user else msg.get("meta", spec.name)
                    with st.container(border=True):
                        render_html(
                            f'<div style="font-size:0.72rem;font-family:var(--font-mono);color:{"#1F5A43" if is_user else "#71717A"};margin-bottom:4px;">{role_label}</div>'
                        )
                        st.markdown(msg["content"])

        user_input = st.chat_input("Tanyakan analisis data terakhir atau minta saran penanganan...")
        prompt_to_send = queued_prompt or user_input

        if prompt_to_send:
            st.session_state["ai_messages"].append({"role": "user", "content": prompt_to_send})
            history_for_api = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state["ai_messages"][-8:]
            ]
            with chat_box:
                with st.container(border=True):
                    render_html('<div style="font-size:0.72rem;font-family:var(--font-mono);color:#1F5A43;margin-bottom:4px;">Anda</div>')
                    st.markdown(prompt_to_send)
                with st.container(border=True):
                    render_html(
                        f'<div style="font-size:0.72rem;font-family:var(--font-mono);color:#71717A;margin-bottom:4px;">{spec.name} · {active_model}</div>'
                    )
                    reply = st.write_stream(
                        stream_chat_completion(
                            provider_id=selected_pid,
                            model=active_model,
                            messages=history_for_api,
                            system_prompt=system_prompt,
                            api_key=session_key,
                            base_url=base_url,
                            temperature=float(temperature),
                        )
                    )
            st.session_state["ai_messages"].append(
                {
                    "role": "assistant",
                    "content": str(reply).strip(),
                    "meta": f"{spec.name} · {active_model}",
                }
            )
            st.rerun()

        with st.expander(f"Lihat konteks yang dikirim ke AI ({len(recent_rows)} data terakhir)", expanded=False):
            st.code(system_prompt, language="text")
