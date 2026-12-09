"""Adapter AI / LLM Utama NVIDIA NIM & Multi-Provider dengan streaming cepat dan konteks 10 menit terakhir."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional, Tuple

import requests

from src.config import ALERT_CLASSES, WAITING_STATUS


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    name: str
    protocol: str  # "nvidia" / "openai_compat" | "offline" | "gemini" | "anthropic" | "ollama"
    default_base_url: str
    default_models: Tuple[str, ...]
    env_key: Optional[str]
    requires_api_key: bool
    note: str


PROVIDERS: Dict[str, ProviderSpec] = {
    "nvidia": ProviderSpec(
        id="nvidia",
        name="NVIDIA NIM",
        protocol="openai_compat",
        default_base_url="https://integrate.api.nvidia.com/v1",
        default_models=(
            "meta/llama-3.3-70b-instruct",
            "meta/llama-3.1-8b-instruct",
            "meta/llama-3.1-70b-instruct",
            "nvidia/llama-3.1-nemotron-70b-instruct",
            "qwen/qwen2.5-72b-instruct",
            "mistralai/mistral-large-2-instruct",
            "deepseek-ai/deepseek-r1",
        ),
        env_key="NVIDIA_API_KEY",
        requires_api_key=True,
        note="Provider utama proyek — API dari build.nvidia.com (nvapi-...).",
    ),
    "offline": ProviderSpec(
        id="offline",
        name="Mode Lokal Offline (Darurat Tanpa Internet)",
        protocol="offline",
        default_base_url="local://navya-safety-engine",
        default_models=("navya-p3k-analyzer-v1",),
        env_key=None,
        requires_api_key=False,
        note="Cadangan 100% offline bila internet terputus untuk analisis data sensor & protokol P3K Karhutla.",
    ),
    "ollama": ProviderSpec(
        id="ollama",
        name="Ollama (Lokal)",
        protocol="ollama",
        default_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        default_models=("llama3.2", "qwen2.5:7b", "gemma3:4b", "qwen3:8b", "mistral"),
        env_key=None,
        requires_api_key=False,
        note="Model lokal offline tanpa API key.",
    ),
    "gemini": ProviderSpec(
        id="gemini",
        name="Google Gemini",
        protocol="gemini",
        default_base_url="https://generativelanguage.googleapis.com/v1beta",
        default_models=("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash", "gemini-2.5-pro"),
        env_key="GEMINI_API_KEY",
        requires_api_key=True,
        note="Opsional: Google AI Studio.",
    ),
    "groq": ProviderSpec(
        id="groq",
        name="Groq",
        protocol="openai_compat",
        default_base_url="https://api.groq.com/openai/v1",
        default_models=("llama-3.3-70b-versatile", "llama-3.1-8b-instant", "qwen/qwen3-32b"),
        env_key="GROQ_API_KEY",
        requires_api_key=True,
        note="Opsional: Groq Cloud.",
    ),
    "openai": ProviderSpec(
        id="openai",
        name="OpenAI",
        protocol="openai_compat",
        default_base_url="https://api.openai.com/v1",
        default_models=("gpt-4.1-mini", "gpt-4.1-nano", "gpt-4o-mini", "gpt-4o"),
        env_key="OPENAI_API_KEY",
        requires_api_key=True,
        note="Opsional: OpenAI API.",
    ),
    "anthropic": ProviderSpec(
        id="anthropic",
        name="Anthropic Claude",
        protocol="anthropic",
        default_base_url="https://api.anthropic.com/v1",
        default_models=("claude-haiku-4-5", "claude-sonnet-4-5", "claude-3-5-haiku-latest"),
        env_key="ANTHROPIC_API_KEY",
        requires_api_key=True,
        note="Opsional: Anthropic Messages API.",
    ),
    "openrouter": ProviderSpec(
        id="openrouter",
        name="OpenRouter",
        protocol="openai_compat",
        default_base_url="https://openrouter.ai/api/v1",
        default_models=("openrouter/free", "meta-llama/llama-3.3-70b-instruct:free", "deepseek/deepseek-chat"),
        env_key="OPENROUTER_API_KEY",
        requires_api_key=True,
        note="Opsional: Multi-model gateway.",
    ),
    "deepseek": ProviderSpec(
        id="deepseek",
        name="DeepSeek",
        protocol="openai_compat",
        default_base_url="https://api.deepseek.com/v1",
        default_models=("deepseek-chat", "deepseek-reasoner"),
        env_key="DEEPSEEK_API_KEY",
        requires_api_key=True,
        note="Opsional: DeepSeek V3 / R1 API.",
    ),
    "custom": ProviderSpec(
        id="custom",
        name="Custom OpenAI-Compatible",
        protocol="openai_compat",
        default_base_url=os.getenv("CUSTOM_LLM_BASE_URL", "http://localhost:1234/v1"),
        default_models=("local-model",),
        env_key="CUSTOM_LLM_API_KEY",
        requires_api_key=False,
        note="Opsional: LM Studio, vLLM, atau gateway lain.",
    ),
}


FIRST_AID_KB: List[Dict[str, Any]] = [
    {
        "keywords": ["kebakaran", "api", "terbakar", "apar", "evakuasi", "prosedur", "darurat"],
        "title": "Protokol Darurat Saat Terjadi Kebakaran (RACE & PASS)",
        "steps": [
            "1. RESCUE: Segera evakuasi diri dan tim menjauh dari titik api sambil bergerak melawan arah angin.",
            "2. ALARM: Hubungi Damkar (**113**), Polisi (**110**), atau BPBD/Darurat Nasional (**112**).",
            "3. CONTAIN & PROTECT: Tutup hidung dan mulut dengan masker N95 atau kain lembap; merangkak rendah bila asap pekat.",
            "4. APAR (PASS): Pull (tarik pin), Aim (arahkan ke pangkal api), Squeeze (tekan tuas), Sweep (sapukan dari jarak 2–3 meter).",
        ],
    },
    {
        "keywords": ["luka bakar", "melepuh", "kulit", "kena panas", "burn"],
        "title": "Pertolongan Pertama Luka Bakar",
        "steps": [
            "1. Hentikan sumber panas; jika pakaian terbakar terapkan *Stop, Drop, and Roll*.",
            "2. Dinginkan dengan **air bersih mengalir bersuhu ruang** selama 15–20 menit (jangan gunakan air es).",
            "3. Lepas aksesoris ketat sebelum membengkak, namun jangan menarik kain yang menempel pada luka.",
            "4. Tutup longgar dengan kasa steril lembap. **Larangan:** jangan oleskan pasta gigi, mentega, kecap, atau minyak.",
            "5. Hubungi RS/Ambulans (**119**) jika luka luas, dalam, atau mengenai wajah/tangan/persendian.",
        ],
    },
    {
        "keywords": ["sesak", "asap", "napas", "nafas", "inhalasi", "karbon", "batuk", "keracunan"],
        "title": "Pertolongan Pertama Menghirup Asap & Sesak Napas",
        "steps": [
            "1. Pindahkan korban segera ke area terbuka berudara bersih melawan arah angin.",
            "2. Posisikan setengah duduk (*semi-Fowler*) dan longgarkan kerah baju atau ikat pinggang.",
            "3. Waspadai tanda bahaya: jelaga di hidung/mulut, suara serak, mengi, atau bibir membiru.",
            "4. Jangan memaksa memberi minum jika korban sesak berat atau kesadaran menurun; segera hubungi **119** untuk terapi oksigen.",
        ],
    },
    {
        "keywords": ["pingsan", "tidak sadar", "rjp", "cpr", "henti napas", "henti jantung", "nadi"],
        "title": "Pertolongan Pertama Korban Pingsan & Henti Napas (DRCAB / RJP)",
        "steps": [
            "1. Pastikan lokasi aman dari api, asap pekat, dan kabel listrik.",
            "2. Cek respons dengan menepuk bahu dan memanggil keras; segera minta bantuan **119 / 112**.",
            "3. Cek napas maksimal 10 detik. Jika bernapas normal, miringkan ke **posisi pemulihan (recovery position)**.",
            "4. Jika tidak bernapas, lakukan kompresi dada RJP di tengah tulang dada (kedalaman 5–6 cm, 100–120x/menit) hingga ambulans tiba.",
        ],
    },
]


def get_env_api_key(provider_id: str) -> str:
    spec = PROVIDERS.get(provider_id)
    if not spec or not spec.env_key:
        return ""
    return os.getenv(spec.env_key, "").strip()


def fetch_provider_models(
    provider_id: str,
    *,
    api_key: str = "",
    base_url: Optional[str] = None,
    timeout: float = 12.0,
) -> Tuple[bool, List[str], str]:
    """Mengambil daftar model langsung dari endpoint API provider."""
    spec = PROVIDERS.get(provider_id)
    if spec is None:
        return False, [], f"Provider tidak dikenal: {provider_id}"
    if spec.protocol == "offline":
        return True, list(spec.default_models), "Mode lokal offline siap tanpa endpoint eksternal."

    resolved_key = api_key.strip() or get_env_api_key(provider_id)
    resolved_base = (base_url or spec.default_base_url).strip().rstrip("/")

    if spec.requires_api_key and not resolved_key:
        return False, [], f"Isi API key {spec.name} terlebih dahulu."

    try:
        if spec.protocol == "ollama":
            resp = requests.get(f"{resolved_base}/api/tags", timeout=timeout)
            if resp.status_code != 200:
                return False, [], _format_http_error(spec.name, resp.status_code, resp.text)
            models = [m["name"] for m in resp.json().get("models", []) if "name" in m]
            return (True, sorted(models), f"{len(models)} model lokal ditemukan.") if models else (False, [], "Belum ada model di Ollama.")

        if spec.protocol == "gemini":
            resp = requests.get(f"{resolved_base}/models", params={"key": resolved_key}, timeout=timeout)
            if resp.status_code != 200:
                return False, [], _format_http_error(spec.name, resp.status_code, resp.text)
            models = [
                str(item.get("name", "")).replace("models/", "")
                for item in resp.json().get("models", [])
                if "generateContent" in item.get("supportedGenerationMethods", []) and item.get("name")
            ]
            return (True, sorted(models, reverse=True), f"{len(models)} model Gemini dimuat.") if models else (False, [], "Daftar model Gemini kosong.")

        if spec.protocol == "anthropic":
            headers = {"x-api-key": resolved_key, "anthropic-version": "2023-06-01"}
            resp = requests.get(f"{resolved_base}/models", headers=headers, timeout=timeout)
            if resp.status_code != 200:
                return False, [], _format_http_error(spec.name, resp.status_code, resp.text)
            models = [str(m["id"]) for m in resp.json().get("data", []) if "id" in m]
            return (True, models, f"{len(models)} model Claude dimuat.") if models else (False, [], "Daftar model Claude kosong.")

        headers: Dict[str, str] = {}
        if resolved_key:
            headers["Authorization"] = f"Bearer {resolved_key}"
        resp = requests.get(f"{resolved_base}/models", headers=headers, timeout=timeout)
        if resp.status_code != 200:
            return False, [], _format_http_error(spec.name, resp.status_code, resp.text)
        raw_items = resp.json().get("data", [])
        models = sorted({str(m["id"]) for m in raw_items if isinstance(m, dict) and m.get("id")})
        return (True, models, f"{len(models)} model dimuat dari {spec.name}.") if models else (False, [], f"Tidak ada model di {spec.name}.")
    except requests.exceptions.ConnectionError:
        return False, [], f"Tidak dapat terhubung ke {resolved_base}."
    except requests.exceptions.Timeout:
        return False, [], f"Waktu tunggu {spec.name} habis."
    except Exception as exc:
        return False, [], f"Gagal memuat model: {exc}"


def _compute_last_10m_summary(recent_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not recent_list:
        return {}
    parsed_rows: List[Tuple[datetime, Dict[str, Any]]] = []
    for row in recent_list:
        try:
            dt = datetime.fromisoformat(str(row.get("timestamp", "")))
            parsed_rows.append((dt, row))
        except ValueError:
            continue

    if not parsed_rows:
        return {}

    latest_dt = parsed_rows[-1][0]
    in_10m = [r for dt, r in parsed_rows if (latest_dt - dt).total_seconds() <= 600]
    if not in_10m:
        in_10m = [parsed_rows[-1][1]]

    temps = [float(r["temperature_c"]) for r in in_10m]
    hums = [float(r["humidity_pct"]) for r in in_10m]
    gases = [float(r["gas_adc"]) for r in in_10m]
    return {
        "samples": len(in_10m),
        "temp_min_max_c": [round(min(temps), 1), round(max(temps), 1)],
        "hum_min_max_pct": [round(min(hums), 1), round(max(hums), 1)],
        "gas_min_max_adc": [int(round(min(gases))), int(round(max(gases)))],
    }


def build_telemetry_context(
    *,
    latest_reading: Optional[Dict[str, Any]],
    recent_readings: Optional[List[Dict[str, Any]]],
    history_summary: Dict[str, Any],
    model_meta: Dict[str, Any],
    connection_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Menyusun konteks aktual untuk chatbot NVIDIA NIM / LLM (termasuk ringkasan 10 menit & laju perubahan)."""
    eval_metrics = model_meta.get("evaluation") or {}
    model_summary = (
        {
            "loaded": True,
            "filename": model_meta.get("filename"),
            "algorithm": model_meta.get("algorithm"),
            "accuracy": eval_metrics.get("accuracy"),
            "feature_importances": model_meta.get("feature_importances", {}),
        }
        if model_meta
        else {"loaded": False}
    )

    recent_list = recent_readings or []
    if not latest_reading and not recent_list:
        return {
            "data_available": False,
            "notice": "Belum ada data sensor masuk. Katakan kepada pengguna bahwa data sensor belum tersedia.",
            "ml_model": model_summary,
            "recent_readings": [],
            "history_summary": history_summary,
        }

    trend: Dict[str, Any] = {}
    if len(recent_list) >= 2:
        first_r, last_r = recent_list[0], recent_list[-1]
        temp_delta = round(float(last_r["temperature_c"]) - float(first_r["temperature_c"]), 2)
        hum_delta = round(float(last_r["humidity_pct"]) - float(first_r["humidity_pct"]), 2)
        gas_delta = round(float(last_r["gas_adc"]) - float(first_r["gas_adc"]), 1)

        temp_rate_per_min = None
        gas_rate_per_min = None
        try:
            dt1 = datetime.fromisoformat(str(first_r["timestamp"]))
            dt2 = datetime.fromisoformat(str(last_r["timestamp"]))
            mins = (dt2 - dt1).total_seconds() / 60.0
            if mins > 0.05:
                temp_rate_per_min = round(temp_delta / mins, 2)
                gas_rate_per_min = round(gas_delta / mins, 1)
        except ValueError:
            pass

        trend = {
            "window": len(recent_list),
            "temp_delta_c": temp_delta,
            "humidity_delta_pct": hum_delta,
            "gas_delta_adc": gas_delta,
            "temp_rate_c_per_min": temp_rate_per_min,
            "gas_rate_adc_per_min": gas_rate_per_min,
        }

    cls_id = latest_reading.get("predicted_class") if latest_reading else None
    is_waiting = bool(connection_info.get("is_waiting", False))
    spec = ALERT_CLASSES.get(int(cls_id)) if cls_id is not None else None

    if spec is None or is_waiting:
        actuator_state = {
            "status": WAITING_STATUS["name"],
            "led": WAITING_STATUS["led_state"],
            "buzzer": WAITING_STATUS["buzzer_state"],
        }
    else:
        actuator_state = {
            "status": spec.name,
            "cmd": spec.pred_command,
            "led": spec.led_state,
            "buzzer": spec.buzzer_state,
        }

    return {
        "data_available": True,
        "latest_reading": {
            "timestamp": latest_reading.get("timestamp"),
            "source": latest_reading.get("source"),
            "age_sec": round(float(connection_info["age_sec"]), 1) if connection_info.get("age_sec") is not None else None,
            "is_stale": is_waiting,
            "temperature_c": latest_reading.get("temperature_c"),
            "humidity_pct": latest_reading.get("humidity_pct"),
            "gas_adc": latest_reading.get("gas_adc"),
        }
        if latest_reading
        else None,
        "ml_prediction": {
            "class_id": cls_id,
            "label": latest_reading.get("predicted_label") if latest_reading else None,
            "confidence": latest_reading.get("confidence") if latest_reading else None,
            "probabilities": latest_reading.get("probabilities", {}) if latest_reading else {},
            "pred_command": latest_reading.get("pred_command") if latest_reading else None,
            "model": model_summary,
        },
        "actuator_state": actuator_state,
        "recent_trend": trend,
        "last_10_minutes_summary": _compute_last_10m_summary(recent_list),
        "recent_readings": recent_list,
        "history_summary": history_summary,
    }


def build_system_prompt(context_payload: Dict[str, Any]) -> str:
    """Menyusun system prompt ketat anti-halusinasi + keahlian Karhutla & P3K."""
    if not context_payload.get("data_available"):
        return (
            "Anda adalah Asisten AI Keselamatan Kebakaran Hutan (Navya Satya: ESP32 + DHT11 + MQ-2 + Model ML) dan P3K darurat.\n"
            "ATURAN WAJIB:\n"
            "1. Gunakan HANYA data yang diberikan; jika data sensor tidak tersedia, katakan secara jujur bahwa data belum tersedia dan JANGAN mengarang nilai sensor, confidence score, atau hasil prediksi.\n"
            "2. Jika pengguna bertanya tentang prosedur darurat kebakaran atau P3K (luka bakar, sesak asap, pingsan/RJP), berikan panduan medis praktis yang aman dan cantumkan kontak darurat Indonesia (Damkar 113, Polisi 110, RS/Ambulans 119, Darurat/BPBD 112).\n"
            "3. Jawab singkat, jelas, terstruktur dalam Bahasa Indonesia, tanpa emoji."
        )

    lr = context_payload.get("latest_reading") or {}
    mp = context_payload.get("ml_prediction") or {}
    act = context_payload.get("actuator_state") or {}
    tr = context_payload.get("recent_trend") or {}
    s10 = context_payload.get("last_10_minutes_summary") or {}
    hs = context_payload.get("history_summary") or {}

    csv_lines = ["waktu,suhu_C,kelembapan_pct,gas_adc,status,conf"]
    for row in context_payload.get("recent_readings", []):
        ts_short = str(row.get("timestamp", ""))[-8:]
        csv_lines.append(
            f"{ts_short},{row.get('temperature_c')},{row.get('humidity_pct')},{row.get('gas_adc')},"
            f"{row.get('predicted_label') or '-'},{row.get('confidence') if row.get('confidence') is not None else '-'}"
        )
    recent_csv = "\n".join(csv_lines)

    return (
        "Anda adalah Asisten AI Operasional & Keselamatan Kebakaran Hutan Navya Satya (ESP32 + DHT11 + MQ-2 3.3V ADC 0-4095 + Model Scikit-learn).\n"
        "ATURAN WAJIB:\n"
        "1. Hanya gunakan data yang diberikan di bawah; jika ada data yang tidak tersedia, katakan tidak tersedia dan DILARANG mengarang angka.\n"
        "2. Jawab dalam Bahasa Indonesia yang ringkas, komunikatif, dan terstruktur tanpa emoji.\n"
        "3. Kaitkan jawaban dengan pembacaan terbaru, tren, dan kelas risiko (0=Aman, 1=Waspada, 2=Siaga, 3=Bahaya).\n"
        "4. Untuk pertanyaan darurat/P3K, berikan langkah bernomor yang akurat dan cantumkan kontak darurat (Damkar 113, Polisi 110, RS/Ambulans 119, BPBD/Darurat 112).\n"
        "5. Selalu akhiri analisis risiko dengan catatan singkat bahwa rekomendasi AI bukan pengganti sistem keselamatan atau keputusan petugas berwenang.\n\n"
        f"PEMBACAAN TERBARU: waktu={lr.get('timestamp')} ({lr.get('source')}, umur={lr.get('age_sec')}d, stale={lr.get('is_stale')}), "
        f"suhu={lr.get('temperature_c')}°C, kelembapan={lr.get('humidity_pct')}%, gas={lr.get('gas_adc')} ADC\n"
        f"PREDIKSI ML: label={mp.get('label')} (kelas={mp.get('class_id')}, conf={mp.get('confidence')}, "
        f"prob={json.dumps(mp.get('probabilities', {}), ensure_ascii=False)}, cmd={mp.get('pred_command')}, "
        f"model={json.dumps(mp.get('model', {}), ensure_ascii=False)})\n"
        f"AKTUATOR: {json.dumps(act, ensure_ascii=False)}\n"
        f"TREN ({tr.get('window', 0)} sampel): delta_suhu={tr.get('temp_delta_c')}°C ({tr.get('temp_rate_c_per_min')} °C/mnt), "
        f"delta_kelembapan={tr.get('humidity_delta_pct')}%, delta_gas={tr.get('gas_delta_adc')} ADC ({tr.get('gas_rate_adc_per_min')} ADC/mnt)\n"
        f"RINGKASAN 10 MENIT TERAKHIR: {json.dumps(s10, ensure_ascii=False)}\n"
        f"RINGKASAN HISTORI ({hs.get('count', 0)} data): suhu={hs.get('temperature_c')}, "
        f"kelembapan={hs.get('humidity_pct')}, gas={hs.get('gas_adc')}, distribusi={hs.get('class_distribution')}\n"
        f"DERET DATA TERAKHIR:\n{recent_csv}"
    )


def generate_offline_assistant_reply(user_query: str, context_payload: Dict[str, Any]) -> str:
    """Mesin analisis cadangan offline (tanpa internet/API key) untuk telemetri & protokol P3K Karhutla."""
    q = (user_query or "").strip().lower()
    data_ok = bool(context_payload.get("data_available"))
    lr = context_payload.get("latest_reading") or {}
    mp = context_payload.get("ml_prediction") or {}
    tr = context_payload.get("recent_trend") or {}

    matched = []
    for entry in FIRST_AID_KB:
        score = sum(2 for kw in entry["keywords"] if kw in q)
        if score > 0:
            matched.append((score, entry))
    matched.sort(key=lambda x: x[0], reverse=True)

    if data_ok and lr:
        conf_pct = f"{float(mp.get('confidence') or 0) * 100:.1f}%" if mp.get("confidence") is not None else "-"
        header = (
            f"**Ringkasan Sensor Terkini ({lr.get('timestamp', '-')})**\n"
            f"- Status Model ML: **{mp.get('label') or 'Belum diklasifikasi'}** (Confidence {conf_pct})\n"
            f"- Suhu: **{lr.get('temperature_c')} °C** | Kelembapan: **{lr.get('humidity_pct')}%** | Gas MQ-2: **{lr.get('gas_adc')} ADC**\n"
        )
        if tr:
            header += (
                f"- Tren {tr.get('window', 0)} sampel terakhir: ΔSuhu **{tr.get('temp_delta_c')}°C**, "
                f"ΔKelembapan **{tr.get('humidity_delta_pct')}%**, ΔGas **{tr.get('gas_delta_adc')} ADC**\n"
            )
    else:
        header = "**Status Sensor:** Data sensor real-time belum tersedia.\n"

    if matched:
        top = matched[0][1]
        steps_txt = "\n".join(top["steps"])
        return (
            f"{header}\n"
            f"**{top['title']}**\n"
            f"{steps_txt}\n\n"
            "**Kontak Darurat:** Damkar **113** | Polisi **110** | RS/Ambulans **119** | BPBD/Darurat **112**.\n\n"
            "*Catatan: Rekomendasi ini bersifat pendukung keputusan dan bukan pengganti sistem keselamatan resmi.*"
        )

    if not data_ok:
        return (
            f"{header}\n"
            "Nyalakan **Simulasi** atau hubungkan **ESP32 via MQTT/Serial** di sidebar untuk membaca data sensor."
        )

    cls_id = mp.get("class_id")
    if cls_id == 3:
        saran = "Status **Bahaya (Kelas 3)**. Segera hubungi Damkar (**113**) dan BPBD/Darurat (**112**), lalu evakuasi melawan arah angin."
    elif cls_id == 2:
        saran = "Status **Siaga (Kelas 2)**. Verifikasi lokasi dengan APD, siagakan APAR/air, dan koordinasikan tim pemadam."
    elif cls_id == 1:
        saran = "Status **Waspada (Kelas 1)**. Pantau terus tren suhu dan MQ-2 dalam 5–10 menit ke depan."
    else:
        saran = "Status **Aman (Kelas 0)**. Parameter berada pada batas normal; lanjutkan pemantauan berkala."

    return f"{header}\n**Rekomendasi:** {saran}\n\n*Catatan: Rekomendasi ini bukan pengganti sistem keselamatan resmi.*"


def _format_http_error(provider_name: str, status_code: int, body_text: str) -> str:
    snippet = body_text.strip().replace("\n", " ")[:180]
    if status_code in (401, 403):
        return f"Autentikasi {provider_name} gagal (HTTP {status_code}). Periksa API key Anda."
    if status_code == 404:
        return f"Endpoint/model {provider_name} tidak ditemukan (HTTP 404). {snippet}"
    if status_code == 429:
        return f"Kuota {provider_name} terlampaui (HTTP 429). Coba beberapa saat lagi."
    if status_code == 503:
        return f"Server {provider_name} sedang sibuk sementara (HTTP 503)."
    return f"Gagal menghubungi {provider_name} (HTTP {status_code}): {snippet}"


def _clean_model_output(raw_text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE)
    if "<think>" in cleaned.lower():
        cleaned = re.split(r"<think>", cleaned, maxsplit=1, flags=re.IGNORECASE)[0]
    return cleaned.strip()


def _is_reasoning_model(model: str) -> bool:
    lower = model.lower()
    return any(tag in lower for tag in ("r1", "reasoner", "qwen3", "gpt-oss", "o1", "o3", "o4", "thinking"))


def _resolve_max_tokens(model: str) -> int:
    return 2560 if _is_reasoning_model(model) else 1024


def stream_chat_completion(
    *,
    provider_id: str,
    model: str,
    messages: List[Dict[str, str]],
    system_prompt: str,
    context_payload: Optional[Dict[str, Any]] = None,
    api_key: str = "",
    base_url: Optional[str] = None,
    temperature: float = 0.2,
    auto_fallback_offline: bool = False,
) -> Iterator[str]:
    """Streaming generator jawaban NVIDIA NIM / provider lain, dengan fallback opsional bila jaringan terputus."""
    spec = PROVIDERS.get(provider_id)
    last_user_msg = messages[-1]["content"] if messages else ""

    if spec is None:
        yield f"Error: Provider tidak dikenal ({provider_id})."
        return

    if spec.protocol == "offline":
        yield generate_offline_assistant_reply(last_user_msg, context_payload or {})
        return

    resolved_key = api_key.strip() or get_env_api_key(provider_id)
    if spec.requires_api_key and not resolved_key:
        if auto_fallback_offline and context_payload is not None:
            yield (
                f"> *Info: API key {spec.name} ({spec.env_key}) belum diisi — memakai cadangan offline.*\n\n"
                + generate_offline_assistant_reply(last_user_msg, context_payload)
            )
            return
        yield f"API key {spec.name} belum diisi. Tambahkan `{spec.env_key}` di file `.env` atau tempel di panel kiri."
        return

    resolved_base = (base_url or spec.default_base_url).strip().rstrip("/")
    resolved_model = model.strip()
    if not resolved_model:
        yield "Error: Nama model kosong."
        return

    try:
        if spec.protocol == "openai_compat":
            yield from _stream_openai_compat(
                spec.name,
                resolved_base,
                resolved_model,
                resolved_key,
                system_prompt,
                messages,
                temperature,
                extra_headers={"HTTP-Referer": "https://navya-satya.local", "X-Title": "Navya Satya"}
                if provider_id == "openrouter"
                else None,
            )
            return
        if spec.protocol == "ollama":
            yield from _stream_ollama(resolved_base, resolved_model, system_prompt, messages, temperature)
            return

        ok, text = send_chat_completion(
            provider_id=provider_id,
            model=resolved_model,
            messages=messages,
            system_prompt=system_prompt,
            api_key=resolved_key,
            base_url=resolved_base,
            temperature=temperature,
            timeout=60.0,
        )
        if not ok:
            raise RuntimeError(text)
        yield text
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout, RuntimeError) as exc:
        if auto_fallback_offline and context_payload is not None:
            yield (
                f"> *Info: Koneksi {spec.name} bermasalah ({exc}) — dialihkan ke cadangan offline.*\n\n"
                + generate_offline_assistant_reply(last_user_msg, context_payload)
            )
            return
        yield f"Gagal menghubungi {spec.name}: {exc}"
    except Exception as exc:
        if auto_fallback_offline and context_payload is not None:
            yield (
                f"> *Info: Kendala {spec.name} ({exc}) — dialihkan ke cadangan offline.*\n\n"
                + generate_offline_assistant_reply(last_user_msg, context_payload)
            )
            return
        yield f"Kesalahan {spec.name}: {exc}"


def _stream_openai_compat(
    provider_name: str,
    base_url: str,
    model: str,
    api_key: str,
    system_prompt: str,
    messages: List[Dict[str, str]],
    temperature: float,
    extra_headers: Optional[Dict[str, str]] = None,
) -> Iterator[str]:
    url = f"{base_url}/chat/completions"
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)

    chat_msgs = [{"role": "system", "content": system_prompt}] + [
        {"role": m["role"], "content": m["content"]} for m in messages
    ]
    payload: Dict[str, Any] = {
        "model": model,
        "messages": chat_msgs,
        "temperature": temperature,
        "max_tokens": _resolve_max_tokens(model),
        "stream": True,
    }

    with requests.post(url, headers=headers, json=payload, timeout=(12, 90), stream=True) as resp:
        if resp.status_code != 200:
            raise RuntimeError(_format_http_error(provider_name, resp.status_code, resp.text))

        in_think = False
        buffer = ""
        emitted_any = False

        resp.encoding = "utf-8"
        for raw_line in resp.iter_lines(decode_unicode=False):
            if not raw_line:
                continue
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            piece = delta.get("content")
            if not piece:
                continue

            buffer += piece
            while True:
                if in_think:
                    end_idx = buffer.lower().find("</think>")
                    if end_idx == -1:
                        if len(buffer) > 10:
                            buffer = buffer[-10:]
                        break
                    buffer = buffer[end_idx + 8 :]
                    in_think = False
                else:
                    start_idx = buffer.lower().find("<think>")
                    if start_idx != -1:
                        if start_idx > 0:
                            out = buffer[:start_idx]
                            emitted_any = True
                            yield out
                        buffer = buffer[start_idx + 7 :]
                        in_think = True
                    else:
                        if len(buffer) > 7:
                            out = buffer[:-7]
                            buffer = buffer[-7:]
                            emitted_any = True
                            yield out
                        break

        if not in_think and buffer:
            emitted_any = True
            yield buffer

        if not emitted_any:
            raise RuntimeError(
                f"Model {model} tidak menghasilkan teks jawaban akhir (token reasoning habis). "
                "Gunakan model chat reguler seperti meta/llama-3.3-70b-instruct."
            )


def _stream_ollama(
    base_url: str,
    model: str,
    system_prompt: str,
    messages: List[Dict[str, str]],
    temperature: float,
) -> Iterator[str]:
    url = f"{base_url}/api/chat"
    chat_msgs = [{"role": "system", "content": system_prompt}] + [
        {"role": m["role"], "content": m["content"]} for m in messages
    ]
    payload = {
        "model": model,
        "messages": chat_msgs,
        "stream": True,
        "options": {"temperature": temperature, "num_predict": _resolve_max_tokens(model)},
    }
    with requests.post(url, json=payload, timeout=(10, 90), stream=True) as resp:
        if resp.status_code != 200:
            raise RuntimeError(_format_http_error("Ollama", resp.status_code, resp.text))
        in_think = False
        resp.encoding = "utf-8"
        for raw_line in resp.iter_lines(decode_unicode=False):
            if not raw_line:
                continue
            try:
                obj = json.loads(raw_line.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                continue
            piece = obj.get("message", {}).get("content", "")
            if not piece:
                continue
            if "<think>" in piece.lower():
                in_think = True
                continue
            if "</think>" in piece.lower():
                in_think = False
                continue
            if not in_think:
                yield piece


def send_chat_completion(
    *,
    provider_id: str,
    model: str,
    messages: List[Dict[str, str]],
    system_prompt: str,
    api_key: str = "",
    base_url: Optional[str] = None,
    temperature: float = 0.2,
    timeout: float = 60.0,
) -> Tuple[bool, str]:
    """Mengirim percakapan non-streaming ke NVIDIA NIM atau provider pilihan."""
    spec = PROVIDERS.get(provider_id)
    if spec is None:
        return False, f"Provider tidak dikenal: {provider_id}"
    if spec.protocol == "offline":
        return True, "Mode Lokal Offline aktif."

    resolved_key = api_key.strip() or get_env_api_key(provider_id)
    if spec.requires_api_key and not resolved_key:
        return False, f"API key {spec.name} ({spec.env_key}) belum diisi."

    resolved_base = (base_url or spec.default_base_url).strip().rstrip("/")
    resolved_model = model.strip()
    if not resolved_model:
        return False, "Nama model tidak boleh kosong."

    try:
        if spec.protocol == "gemini":
            return _call_gemini(resolved_base, resolved_model, resolved_key, system_prompt, messages, temperature, timeout)
        if spec.protocol == "anthropic":
            return _call_anthropic(resolved_base, resolved_model, resolved_key, system_prompt, messages, temperature, timeout)
        if spec.protocol == "ollama":
            return _call_ollama(resolved_base, resolved_model, system_prompt, messages, temperature, timeout)
        return _call_openai_compat(
            spec.name,
            resolved_base,
            resolved_model,
            resolved_key,
            system_prompt,
            messages,
            temperature,
            timeout,
            extra_headers={"HTTP-Referer": "https://navya-satya.local", "X-Title": "Navya Satya"}
            if provider_id == "openrouter"
            else None,
        )
    except requests.exceptions.ConnectionError:
        return False, f"Gagal terhubung ke {spec.name} ({resolved_base})."
    except requests.exceptions.Timeout:
        return False, f"Waktu tunggu {spec.name} habis ({int(timeout)}d)."
    except Exception as exc:
        return False, f"Kesalahan {spec.name}: {exc}"


def _call_gemini(
    base_url: str,
    model: str,
    api_key: str,
    system_prompt: str,
    messages: List[Dict[str, str]],
    temperature: float,
    timeout: float,
) -> Tuple[bool, str]:
    clean_model = model.replace("models/", "")
    url = f"{base_url}/models/{clean_model}:generateContent"
    contents = [
        {"role": "model" if msg["role"] == "assistant" else "user", "parts": [{"text": msg["content"]}]}
        for msg in messages
    ]
    gen_cfg: Dict[str, Any] = {"temperature": temperature, "maxOutputTokens": _resolve_max_tokens(clean_model)}
    if "2.5-flash" in clean_model:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": gen_cfg,
    }
    resp = requests.post(url, params={"key": api_key}, json=payload, timeout=(10, timeout))
    if resp.status_code != 200:
        return False, _format_http_error("Google Gemini", resp.status_code, resp.text)

    candidates = resp.json().get("candidates", [])
    if not candidates:
        return False, "Google Gemini tidak mengembalikan jawaban."
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(part.get("text", "") for part in parts if not part.get("thought")).strip()
    text = _clean_model_output(text)
    return (True, text) if text else (False, "Respons Google Gemini kosong.")


def _call_anthropic(
    base_url: str,
    model: str,
    api_key: str,
    system_prompt: str,
    messages: List[Dict[str, str]],
    temperature: float,
    timeout: float,
) -> Tuple[bool, str]:
    url = f"{base_url}/messages"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    clean_msgs = [
        {"role": "assistant" if m["role"] == "assistant" else "user", "content": m["content"]}
        for m in messages
    ]
    payload = {
        "model": model,
        "max_tokens": _resolve_max_tokens(model),
        "temperature": temperature,
        "system": system_prompt,
        "messages": clean_msgs,
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=(10, timeout))
    if resp.status_code != 200:
        return False, _format_http_error("Anthropic Claude", resp.status_code, resp.text)

    blocks = resp.json().get("content", [])
    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
    text = _clean_model_output(text)
    return (True, text) if text else (False, "Respons Anthropic Claude kosong.")


def _call_ollama(
    base_url: str,
    model: str,
    system_prompt: str,
    messages: List[Dict[str, str]],
    temperature: float,
    timeout: float,
) -> Tuple[bool, str]:
    url = f"{base_url}/api/chat"
    chat_msgs = [{"role": "system", "content": system_prompt}] + [
        {"role": m["role"], "content": m["content"]} for m in messages
    ]
    payload = {
        "model": model,
        "messages": chat_msgs,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": _resolve_max_tokens(model)},
    }
    resp = requests.post(url, json=payload, timeout=(10, timeout))
    if resp.status_code != 200:
        return False, _format_http_error("Ollama", resp.status_code, resp.text)

    text = _clean_model_output(str(resp.json().get("message", {}).get("content") or ""))
    return (True, text) if text else (False, "Respons Ollama kosong.")


def _call_openai_compat(
    provider_name: str,
    base_url: str,
    model: str,
    api_key: str,
    system_prompt: str,
    messages: List[Dict[str, str]],
    temperature: float,
    timeout: float,
    extra_headers: Optional[Dict[str, str]] = None,
) -> Tuple[bool, str]:
    url = f"{base_url}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)

    chat_msgs = [{"role": "system", "content": system_prompt}] + [
        {"role": m["role"], "content": m["content"]} for m in messages
    ]
    payload = {
        "model": model,
        "messages": chat_msgs,
        "temperature": temperature,
        "max_tokens": _resolve_max_tokens(model),
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=(10, timeout))
    if resp.status_code != 200:
        return False, _format_http_error(provider_name, resp.status_code, resp.text)

    choices = resp.json().get("choices", [])
    if not choices:
        return False, f"{provider_name} tidak mengembalikan jawaban."
    msg_obj = choices[0].get("message", {})
    raw_content = str(msg_obj.get("content") or "").strip()
    text = _clean_model_output(raw_content)
    if text:
        return True, text
    if msg_obj.get("reasoning_content") or "<think>" in raw_content.lower():
        return False, (
            f"Model reasoning ({model}) kehabisan token berpikir sebelum menulis jawaban akhir. "
            "Pilih model chat reguler seperti meta/llama-3.3-70b-instruct."
        )
    return False, f"Respons {provider_name} kosong."


def test_provider_connection(
    *,
    provider_id: str,
    model: str,
    api_key: str = "",
    base_url: Optional[str] = None,
) -> Tuple[bool, str]:
    """Menguji konektivitas provider LLM (default NVIDIA NIM) dengan permintaan ping ringan."""
    ok, reply = send_chat_completion(
        provider_id=provider_id,
        model=model,
        messages=[{"role": "user", "content": "Balas: OK"}],
        system_prompt="Balas tepat satu kata: OK",
        api_key=api_key,
        base_url=base_url,
        temperature=0.0,
        timeout=25.0,
    )
    if ok:
        return True, f"Terhubung ke {PROVIDERS[provider_id].name} ({model})."
    return False, reply