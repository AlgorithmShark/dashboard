"""Tampilan Model ML — Unggah & Kelola Model .joblib Hasil Training Sendiri serta Evaluasi CSV Uji."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import ALERT_CLASSES, MODEL_ARTIFACT_PATH, MODEL_META_PATH, MODELS_DIR
from src.iot_client import IoTBridge
from src.ml_engine import (
    activate_existing_joblib,
    evaluate_model_on_csv,
    list_available_joblib_files,
    predict_sample,
    save_uploaded_joblib,
)
from src.styles import plotly_base_layout, render_html, render_page_header, status_pill


def _build_confusion_matrix_fig(cm: list[list[int]], class_names: list[str]) -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=class_names,
            y=class_names,
            text=cm,
            texttemplate="%{text}",
            textfont={"family": "JetBrains Mono, monospace", "size": 13},
            colorscale=[
                [0.0, "#F6F5F1"],
                [0.45, "#C3E1D0"],
                [1.0, "#1F5A43"],
            ],
            showscale=False,
            hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}<extra></extra>",
        )
    )
    layout = plotly_base_layout(height=310)
    layout.update(
        {
            "margin": {"l": 72, "r": 24, "t": 16, "b": 56},
            "xaxis": {
                "title": {"text": "Prediksi Model", "font": {"size": 12, "color": "#52525B"}},
                "side": "bottom",
                "tickfont": {"size": 12, "color": "#18181B"},
            },
            "yaxis": {
                "title": {"text": "Label Aktual", "font": {"size": 12, "color": "#52525B"}},
                "autorange": "reversed",
                "tickfont": {"size": 12, "color": "#18181B"},
            },
        }
    )
    fig.update_layout(**layout)
    return fig


def _build_feature_importance_fig(importances: dict[str, float]) -> go.Figure:
    items = sorted(importances.items(), key=lambda kv: kv[1])
    y_labels = [k for k, _ in items]
    x_vals = [round(v * 100.0, 1) for _, v in items]
    colors = ["#A1A1AA"] * (len(items) - 1) + ["#1F5A43"] if items else []

    fig = go.Figure(
        go.Bar(
            x=x_vals,
            y=y_labels,
            orientation="h",
            marker={"color": colors},
            text=[f"{v:.1f}%" for v in x_vals],
            textposition="outside",
            textfont={"family": "JetBrains Mono, monospace", "size": 12, "color": "#18181B"},
            hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
        )
    )
    layout = plotly_base_layout(height=210)
    layout.update(
        {
            "margin": {"l": 140, "r": 48, "t": 10, "b": 28},
            "xaxis": {
                "range": [0, max(x_vals + [40]) * 1.18],
                "showgrid": True,
                "gridcolor": "rgba(24, 24, 27, 0.07)",
                "ticksuffix": "%",
                "tickfont": {"family": "JetBrains Mono, monospace", "size": 11, "color": "#71717A"},
            },
            "yaxis": {"tickfont": {"size": 12, "color": "#18181B"}},
        }
    )
    fig.update_layout(**layout)
    return fig


def render_model_ml_view(bridge: IoTBridge) -> None:
    snap = bridge.get_snapshot()
    model_loaded = snap["model_loaded"]
    meta = snap["model_meta"]

    if model_loaded:
        pills = (
            status_pill(f"Aktif: {meta.get('filename', 'navya_model.joblib')}", "#1E6B47", mono=True)
            + status_pill(f"Estimator: {meta.get('algorithm', '-')}")
        )
        eval_m = meta.get("evaluation") or {}
        if "accuracy" in eval_m:
            pills += status_pill(f"Akurasi uji {eval_m['accuracy'] * 100:.1f}%", mono=True)
    else:
        pills = status_pill("Model .joblib belum dimuat", "#A15C07")

    render_page_header(
        title="Model ML",
        subtitle="Muat file .joblib hasil training sendiri dan evaluasi opsional CSV uji",
        pills_html=pills,
    )

    tab_model, tab_eval = st.tabs(["Model Aktif", "Evaluasi CSV"])

    # ---------------- TAB 1: MODEL .JOBLIB AKTIF ----------------
    with tab_model:
        col_left, col_right = st.columns([1.15, 1.0], gap="large")

        with col_left:
            with st.container(border=True):
                render_html(
                    """
                    <div class="ns-panel-head">
                        <span class="ns-panel-title">Unggah Model .joblib</span>
                        <span class="ns-panel-meta">models/navya_model.joblib</span>
                    </div>
                    <div style="font-size:0.82rem;color:#52525B;line-height:1.5;margin-bottom:10px;">
                        Mendukung estimator, <code>Pipeline</code>, atau dict Scikit-learn (3 fitur sensor, kelas 0–3).
                    </div>
                    """
                )
                uploaded = st.file_uploader(
                    "Pilih file model Scikit-learn (.joblib)",
                    type=["joblib"],
                    key="joblib_model_uploader",
                )
                if uploaded is not None:
                    if st.button("Validasi & Aktifkan Model .joblib", type="primary", width="stretch"):
                        try:
                            bundle = save_uploaded_joblib(uploaded, uploaded.name)
                            bridge.reload_model(bundle)
                            st.success(
                                f"Model {uploaded.name} ({bundle['meta']['algorithm']}) berhasil divalidasi dan diaktifkan."
                            )
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Gagal memuat file .joblib: {exc}")

            # Pemilih file .joblib yang sudah ditaruh manual di folder models/
            existing_files = list_available_joblib_files(MODELS_DIR)
            with st.container(border=True):
                render_html(
                    f"""
                    <div class="ns-panel-head">
                        <span class="ns-panel-title">File .joblib di Folder Lokal</span>
                        <span class="ns-panel-meta">{len(existing_files)} file di models/</span>
                    </div>
                    """
                )
                if not existing_files:
                    st.caption(
                        "Belum ada file .joblib di folder models/. Unggah lewat form di atas atau salin file .joblib Anda ke d:\\FishCode\\dashboard\\models\\."
                    )
                else:
                    chosen_file = st.selectbox(
                        "Pilih file .joblib",
                        options=existing_files,
                        format_func=lambda p: p.name,
                    )
                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("Muat file terpilih", width="stretch"):
                            try:
                                bundle = activate_existing_joblib(chosen_file)
                                bridge.reload_model(bundle)
                                st.success(f"Model {chosen_file.name} aktif.")
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Gagal memuat {chosen_file.name}: {exc}")
                    with b2:
                        if model_loaded and st.button("Lepas model aktif", width="stretch"):
                            MODEL_ARTIFACT_PATH.unlink(missing_ok=True)
                            MODEL_META_PATH.unlink(missing_ok=True)
                            bridge.unload_model()
                            st.rerun()

            with st.expander("Format ekspor .joblib yang direkomendasikan dari Notebook / Colab"):
                st.code(
                    """import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Urutan fitur: temperature_c, humidity_pct, gas_adc
# Label: 0 (Aman), 1 (Waspada), 2 (Siaga), 3 (Bahaya)
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(n_estimators=150, random_state=42)),
])
pipe.fit(X_train, y_train)

joblib.dump(pipe, "navya_model.joblib")
""",
                    language="python",
                )

        with col_right:
            if not model_loaded:
                render_html(
                    """
                    <div class="ns-empty-state" style="margin-bottom:16px;">
                        <div class="ns-empty-title">Model belum dimuat</div>
                        <div class="ns-empty-body">
                            Data sensor tetap masuk normal, tetapi prediksi dan perintah PRED ke ESP32 aktif setelah file .joblib diunggah.
                        </div>
                    </div>
                    <div class="ns-panel">
                        <div class="ns-panel-head">
                            <span class="ns-panel-title">Kontrak Input & Output Model</span>
                            <span class="ns-panel-meta">Scikit-learn</span>
                        </div>
                        <div style="font-size:0.82rem;color:#52525B;line-height:1.7;">
                            <div><strong style="color:#18181B;font-weight:500;">3 fitur masukan:</strong> <code>temperature_c</code> (°C), <code>humidity_pct</code> (%), <code>gas_adc</code> (0–4095)</div>
                            <div><strong style="color:#18181B;font-weight:500;">4 kelas keluaran:</strong> <code>0</code> Aman · <code>1</code> Waspada · <code>2</code> Siaga · <code>3</code> Bahaya</div>
                            <div><strong style="color:#18181B;font-weight:500;">Kompatibilitas:</strong> Estimator langsung, <code>Pipeline</code>, atau dict <code>{"model", "scaler", "label_encoder"}</code></div>
                        </div>
                    </div>
                    """
                )
                if snap.get("model_error"):
                    st.error(snap["model_error"])
            else:
                feat_list = ", ".join(meta.get("feature_names", []))
                cls_list = ", ".join(meta.get("class_names", []))
                proba_str = "Didukung (predict_proba)" if meta.get("has_proba") else "Tidak tersedia (confidence 100%)"
                render_html(
                    f"""
                    <div class="ns-panel">
                        <div class="ns-panel-head">
                            <span class="ns-panel-title">Inspeksi Model Aktif</span>
                            <span class="ns-panel-meta">{meta.get('loaded_at', '-')}</span>
                        </div>
                        <div style="font-size:0.83rem;color:#52525B;line-height:1.75;font-variant-numeric:tabular-nums;">
                            <div>File model: <strong style="color:#18181B;font-weight:500;">{meta.get('filename', '-')}</strong></div>
                            <div>Algoritma / kelas: <strong style="color:#18181B;font-weight:500;">{meta.get('algorithm', '-')}</strong></div>
                            <div>Fitur terdeteksi: <code style="font-size:0.78rem;">{feat_list}</code></div>
                            <div>Kelas output: <strong style="color:#18181B;font-weight:500;">{cls_list}</strong></div>
                            <div>Probabilitas: <strong style="color:#18181B;font-weight:500;">{proba_str}</strong></div>
                        </div>
                    </div>
                    """
                )

                # Uji prediksi cepat 1 sampel pada model .joblib aktif
                with st.container(border=True):
                    render_html(
                        """
                        <div class="ns-panel-head">
                            <span class="ns-panel-title">Uji Prediksi Cepat</span>
                            <span class="ns-panel-meta">Verifikasi langsung inferensi .joblib</span>
                        </div>
                        """
                    )
                    q1, q2, q3 = st.columns(3)
                    with q1:
                        t_in = st.number_input("Suhu (C)", min_value=0.0, max_value=80.0, value=36.0, step=0.5)
                    with q2:
                        h_in = st.number_input("Kelembapan (%)", min_value=0.0, max_value=100.0, value=40.0, step=1.0)
                    with q3:
                        g_in = st.number_input("Gas MQ-2 (ADC)", min_value=0, max_value=4095, value=1600, step=25)

                    if st.button("Uji inferensi", width="stretch"):
                        try:
                            res = predict_sample(bridge.model_bundle, float(t_in), float(h_in), float(g_in))
                            spec = ALERT_CLASSES[res.class_id]
                            st.success(
                                f"Hasil: Kelas {res.class_id} · {res.label} ({res.pred_command}) — "
                                f"Confidence {res.confidence * 100:.1f}% · Aktuator: {spec.led_state}, Buzzer {spec.buzzer_state}."
                            )
                        except Exception as exc:
                            st.error(f"Inferensi gagal: {exc}")

                fi = meta.get("feature_importances", {})
                if fi:
                    with st.container(border=True):
                        render_html(
                            """
                            <div class="ns-panel-head">
                                <span class="ns-panel-title">Kontribusi Fitur Sensor</span>
                                <span class="ns-panel-meta">Dari atribut model .joblib</span>
                            </div>
                            """
                        )
                        st.plotly_chart(_build_feature_importance_fig(fi), width="stretch", config={"displayModeBar": False})

    # ---------------- TAB 2: EVALUASI MODEL PADA CSV UJI ----------------
    with tab_eval:
        if not model_loaded:
            render_html(
                """
                <div class="ns-empty-state">
                    <div class="ns-empty-title">Muat model .joblib terlebih dahulu</div>
                    <div class="ns-empty-body">
                        Unggah model .joblib Anda di tab Model .joblib Aktif untuk mengevaluasi performanya terhadap data uji CSV.
                    </div>
                </div>
                """
            )
            return

        with st.container(border=True):
            render_html(
                """
                <div class="ns-panel-head">
                    <span class="ns-panel-title">Evaluasi Model Aktif dengan CSV Uji (Tanpa Melatih Ulang)</span>
                    <span class="ns-panel-meta">Section E: Accuracy, Precision, Recall, F1, Confusion Matrix</span>
                </div>
                <div style="font-size:0.83rem;color:#52525B;line-height:1.5;margin-bottom:10px;">
                    Unggah file CSV data uji berlabel (<code>temperature_c</code>, <code>humidity_pct</code>, <code>gas_adc</code>, <code>label</code>)
                    untuk menghitung metrik evaluasi langsung dari file <code>.joblib</code> Anda dan menampilkannya pada dashboard.
                </div>
                """
            )
            eval_csv = st.file_uploader("Pilih file CSV uji berlabel", type=["csv"], key="eval_test_csv")
            if eval_csv is not None:
                if st.button("Hitung Metrik Evaluasi", type="primary"):
                    try:
                        df_test = pd.read_csv(eval_csv)
                        updated = evaluate_model_on_csv(bridge.model_bundle, df_test, dataset_name=eval_csv.name)
                        bridge.reload_model(updated)
                        st.success(f"Evaluasi selesai pada {updated['meta']['eval_rows']} baris data uji ({eval_csv.name}).")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Gagal mengevaluasi CSV: {exc}")

        metrics = meta.get("evaluation") or {}
        if not metrics:
            st.caption("Belum ada hasil evaluasi tersimpan untuk model ini. Unggah CSV uji di atas jika ingin menampilkan metrik Section E.")
            return

        acc = metrics.get("accuracy", 0.0) * 100
        prec = metrics.get("precision_weighted", 0.0) * 100
        rec = metrics.get("recall_weighted", 0.0) * 100
        f1 = metrics.get("f1_weighted", 0.0) * 100

        render_html(
            f"""
            <div style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;margin-top:16px;margin-bottom:20px;">
                <div class="ns-stat-card">
                    <div class="ns-stat-label"><span>Accuracy</span><span class="ns-stat-pin">CSV uji</span></div>
                    <div class="ns-stat-value-row"><span class="ns-stat-value">{acc:.1f}</span><span class="ns-stat-unit">%</span></div>
                    <div class="ns-stat-delta">{meta.get('eval_rows', '-')} sampel uji</div>
                </div>
                <div class="ns-stat-card">
                    <div class="ns-stat-label"><span>Precision</span><span class="ns-stat-pin">Weighted</span></div>
                    <div class="ns-stat-value-row"><span class="ns-stat-value">{prec:.1f}</span><span class="ns-stat-unit">%</span></div>
                    <div class="ns-stat-delta">Macro: {metrics.get('precision_macro', 0.0) * 100:.1f}%</div>
                </div>
                <div class="ns-stat-card">
                    <div class="ns-stat-label"><span>Recall</span><span class="ns-stat-pin">Weighted</span></div>
                    <div class="ns-stat-value-row"><span class="ns-stat-value">{rec:.1f}</span><span class="ns-stat-unit">%</span></div>
                    <div class="ns-stat-delta">Macro: {metrics.get('recall_macro', 0.0) * 100:.1f}%</div>
                </div>
                <div class="ns-stat-card">
                    <div class="ns-stat-label"><span>F1-Score</span><span class="ns-stat-pin">Weighted</span></div>
                    <div class="ns-stat-value-row"><span class="ns-stat-value">{f1:.1f}</span><span class="ns-stat-unit">%</span></div>
                    <div class="ns-stat-delta">Macro: {metrics.get('f1_macro', 0.0) * 100:.1f}%</div>
                </div>
            </div>
            """
        )

        cm = meta.get("confusion_matrix", [])
        class_names = meta.get("class_names", ["Aman", "Waspada", "Siaga", "Bahaya"])
        report = meta.get("classification_report", {})

        ev_c1, ev_c2 = st.columns([1.05, 1.0], gap="large")
        with ev_c1:
            if cm:
                with st.container(border=True):
                    render_html(
                        f"""
                        <div class="ns-panel-head">
                            <span class="ns-panel-title">Confusion Matrix</span>
                            <span class="ns-panel-meta">{meta.get('eval_dataset_name', '-')}</span>
                        </div>
                        """
                    )
                    st.plotly_chart(_build_confusion_matrix_fig(cm, class_names), width="stretch", config={"displayModeBar": False})

        with ev_c2:
            if report:
                rows = []
                for cname in class_names:
                    if cname in report:
                        entry = report[cname]
                        rows.append(
                            {
                                "Kelas": cname,
                                "Precision": f"{entry['precision'] * 100:.1f}%",
                                "Recall": f"{entry['recall'] * 100:.1f}%",
                                "F1-Score": f"{entry['f1-score'] * 100:.1f}%",
                                "Support": int(entry["support"]),
                            }
                        )
                if rows:
                    with st.container(border=True):
                        render_html(
                            '<div class="ns-panel-head"><span class="ns-panel-title">Laporan Klasifikasi per Kelas</span></div>'
                        )
                        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
