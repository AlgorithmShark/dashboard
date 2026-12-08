"""Adapter AI / LLM Multi-Provider (termasuk NVIDIA NIM) dengan streaming cepat, compact context, dan live model discovery."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple

import requests

from src.config import ALERT_CLASSES, WAITING_STATUS


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    name: str
    protocol: str  # "gemini" | "openai_compat" | "anthropic" | "ollama"
    default_base_url: str
    default_models: Tuple[str, ...]
    env_key: Optional[str]
    requires_api_key: bool
    note: str


PROVIDERS: Dict[str, ProviderSpec] = {
    "opencode": ProviderSpec(
        id="opencode",
        name="OpenCode Zen (Free)",
        protocol="openai_compat",
        default_base_url="https://opencode.ai/zen/v1",
        default_models=(
            "deepseek-v4.1-flash-free",
            "nemotron-3.5-lightning-free",
            "nemotron-3.5-super-vl-free",
            "big-pickle",
            "flint-40b-free",
            "hy4-flash-free",
            "mimo-v2.6-flash-free",
            "iceman-free",
            "jev-1.13-free",
            "seaglass-alpha-free",
            "subq-savant-1.4-free",
            "tinsel-alpha-free",
        ),
        env_key="OPENCODE_API_KEY",
        requires_api_key=False,
        note="Model gratis OpenCode Zen (tanpa API key via Bearer public, atau isi API key untuk semua model).",
    ),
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
        note="API dari build.nvidia.com (nvapi-...).",
    ),
    "gemini": ProviderSpec(
        id="gemini",
        name="Google Gemini",
        protocol="gemini",
        default_base_url="https://generativelanguage.googleapis.com/v1beta",
        default_models=(
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-2.0-flash",
            "gemini-2.5-pro",
        ),
        env_key="GEMINI_API_KEY",
        requires_api_key=True,
        note="Google AI Studio (mendukung free tier).",
    ),
    "groq": ProviderSpec(
        id="groq",
        name="Groq",
        protocol="openai_compat",
        default_base_url="https://api.groq.com/openai/v1",
        default_models=(
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b",
            "qwen/qwen3-32b",
        ),
        env_key="GROQ_API_KEY",
        requires_api_key=True,
        note="Inferensi sangat cepat dengan kuota gratis.",
    ),
    "openai": ProviderSpec(
        id="openai",
        name="OpenAI",
        protocol="openai_compat",
        default_base_url="https://api.openai.com/v1",
        default_models=(
            "gpt-4.1-mini",
            "gpt-4.1-nano",
            "gpt-4.1",
            "gpt-4o-mini",
            "gpt-4o",
            "o4-mini",
        ),
        env_key="OPENAI_API_KEY",
        requires_api_key=True,
        note="OpenAI Chat Completions API.",
    ),
    "anthropic": ProviderSpec(
        id="anthropic",
        name="Anthropic Claude",
        protocol="anthropic",
        default_base_url="https://api.anthropic.com/v1",
        default_models=(
            "claude-haiku-4-5",
            "claude-sonnet-4-5",
            "claude-sonnet-4-20250514",
            "claude-opus-4-1",
            "claude-3-5-haiku-latest",
        ),
        env_key="ANTHROPIC_API_KEY",
        requires_api_key=True,
        note="Anthropic Messages API.",
    ),
    "openrouter": ProviderSpec(
        id="openrouter",
        name="OpenRouter",
        protocol="openai_compat",
        default_base_url="https://openrouter.ai/api/v1",
        default_models=(
            "openrouter/free",
            "meta-llama/llama-3.3-70b-instruct:free",
            "google/gemma-3-27b-it:free",
            "deepseek/deepseek-chat",
            "openai/gpt-4.1-mini",
            "anthropic/claude-sonnet-4",
        ),
        env_key="OPENROUTER_API_KEY",
        requires_api_key=True,
        note="Multi-model gateway (termasuk rute :free).",
    ),
    "deepseek": ProviderSpec(
        id="deepseek",
        name="DeepSeek",
        protocol="openai_compat",
        default_base_url="https://api.deepseek.com/v1",
        default_models=(
            "deepseek-chat",
            "deepseek-reasoner",
        ),
        env_key="DEEPSEEK_API_KEY",
        requires_api_key=True,
        note="DeepSeek V3 / R1 API.",
    ),
    "ollama": ProviderSpec(
        id="ollama",
        name="Ollama (Lokal)",
        protocol="ollama",
        default_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        default_models=(
            "llama3.2",
            "qwen2.5:7b",
            "gemma3:4b",
            "qwen3:8b",
            "deepseek-r1:8b",
            "mistral",
        ),
        env_key=None,
        requires_api_key=False,
        note="Model lokal offline tanpa API key.",
    ),
    "custom": ProviderSpec(
        id="custom",
        name="Custom OpenAI-Compatible",
        protocol="openai_compat",
        default_base_url=os.getenv("CUSTOM_LLM_BASE_URL", "http://localhost:1234/v1"),
        default_models=("local-model",),
        env_key="CUSTOM_LLM_API_KEY",
        requires_api_key=False,
        note="LM Studio, vLLM, Mistral, Together, atau gateway lain.",
    ),
}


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

    resolved_key = api_key.strip() or get_env_api_key(provider_id)
    if provider_id == "opencode" and not resolved_key:
        resolved_key = "public"
    resolved_base = (base_url or spec.default_base_url).strip().rstrip("/")

    if spec.requires_api_key and provider_id != "openrouter" and not resolved_key:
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
        if provider_id == "opencode":
            free_only = [m for m in models if m.lower().endswith("-free") or m == "big-pickle"]
            if resolved_key == "public" and free_only:
                models = free_only
            elif free_only:
                models = free_only + [m for m in models if m not in free_only]
        return (True, models, f"{len(models)} model dimuat dari {spec.name}.") if models else (False, [], f"Tidak ada model di {spec.name}.")
    except requests.exceptions.ConnectionError:
        return False, [], f"Tidak dapat terhubung ke {resolved_base}."
    except requests.exceptions.Timeout:
        return False, [], f"Waktu tunggu {spec.name} habis."
    except Exception as exc:
        return False, [], f"Gagal memuat model: {exc}"


def build_telemetry_context(
    *,
    latest_reading: Optional[Dict[str, Any]],
    recent_readings: Optional[List[Dict[str, Any]]],
    history_summary: Dict[str, Any],
    model_meta: Dict[str, Any],
    connection_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Menyusun konteks aktual untuk chatbot LLM."""
    eval_metrics = model_meta.get("evaluation") or {}
    model_summary = (
        {
            "loaded": True,
            "filename": model_meta.get("filename"),
            "algorithm": model_meta.get("algorithm"),
            "accuracy": eval_metrics.get("accuracy"),
        }
        if model_meta
        else {"loaded": False}
    )

    recent_list = recent_readings or []
    if not latest_reading and not recent_list:
        return {
            "data_available": False,
            "notice": "Belum ada data sensor masuk.",
            "ml_model": model_summary,
            "recent_readings": [],
            "history_summary": history_summary,
        }

    trend: Dict[str, Any] = {}
    if len(recent_list) >= 2:
        first_r, last_r = recent_list[0], recent_list[-1]
        trend = {
            "window": len(recent_list),
            "temp_delta_c": round(float(last_r["temperature_c"]) - float(first_r["temperature_c"]), 2),
            "humidity_delta_pct": round(float(last_r["humidity_pct"]) - float(first_r["humidity_pct"]), 2),
            "gas_delta_adc": round(float(last_r["gas_adc"]) - float(first_r["gas_adc"]), 1),
        }

    cls_id = latest_reading.get("predicted_class") if latest_reading else None
    is_waiting = bool(connection_info.get("is_waiting", False))
    spec = ALERT_CLASSES.get(int(cls_id)) if cls_id is not None else None

    if spec is None or is_waiting:
        actuator_state = {"status": WAITING_STATUS["name"], "led": WAITING_STATUS["led_state"], "buzzer": WAITING_STATUS["buzzer_state"]}
    else:
        actuator_state = {"status": spec.name, "cmd": spec.pred_command, "led": spec.led_state, "buzzer": spec.buzzer_state}

    return {
        "data_available": True,
        "latest_reading": {
            "timestamp": latest_reading.get("timestamp"),
            "source": latest_reading.get("source"),
            "age_sec": round(float(connection_info["age_sec"]), 1) if connection_info.get("age_sec") is not None else None,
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
        "recent_readings": recent_list,
        "history_summary": history_summary,
    }


def build_system_prompt(context_payload: Dict[str, Any]) -> str:
    """Menyusun system prompt ringkas (CSV padat agar token input kecil dan respons LLM cepat)."""
    if not context_payload.get("data_available"):
        return (
            "Anda adalah chatbot analis sistem deteksi kebakaran hutan Navya Satya (ESP32 DHT11 + MQ-2 + ML). "
            "Jawab singkat dalam Bahasa Indonesia tanpa emoji. Saat ini belum ada data sensor masuk, "
            "nyatakan secara jelas jika user menanyakan nilai sensor dan jangan mengarang angka."
        )

    lr = context_payload.get("latest_reading") or {}
    mp = context_payload.get("ml_prediction") or {}
    act = context_payload.get("actuator_state") or {}
    tr = context_payload.get("recent_trend") or {}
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
        "Anda adalah chatbot analis operasional Navya Satya (Pendeteksi Kebakaran Hutan / Karhutla: ESP32 + DHT11 + MQ-2 3.3V ADC 0-4095 + Model ML).\n"
        "ATURAN:\n"
        "- Jawab dalam Bahasa Indonesia yang ringkas, jelas, langsung ke inti, tanpa emoji.\n"
        "- Gunakan HANYA angka dari DATA AKTUAL di bawah; dilarang mengarang angka.\n"
        "- Analisis pola data terakhir dan berikan saran praktis sesuai pertanyaan user.\n"
        "- Kelas: 0=Aman, 1=Waspada, 2=Siaga, 3=Bahaya. Jika Siaga/Bahaya, ingatkan singkat bahwa AI hanya pendukung keputusan.\n\n"
        f"TERBARU: waktu={lr.get('timestamp')} ({lr.get('source')}, umur={lr.get('age_sec')}d), "
        f"suhu={lr.get('temperature_c')}°C, kelembapan={lr.get('humidity_pct')}%, gas={lr.get('gas_adc')} ADC\n"
        f"PREDIKSI ML: label={mp.get('label')} (kelas={mp.get('class_id')}, conf={mp.get('confidence')}, "
        f"prob={json.dumps(mp.get('probabilities', {}), ensure_ascii=False)}, cmd={mp.get('pred_command')})\n"
        f"AKTUATOR: {json.dumps(act, ensure_ascii=False)}\n"
        f"TREN ({tr.get('window', 0)} data terakhir): delta_suhu={tr.get('temp_delta_c')}°C, "
        f"delta_kelembapan={tr.get('humidity_delta_pct')}%, delta_gas={tr.get('gas_delta_adc')} ADC\n"
        f"RINGKASAN HISTORI ({hs.get('count', 0)} data): suhu={hs.get('temperature_c')}, "
        f"kelembapan={hs.get('humidity_pct')}, gas={hs.get('gas_adc')}, distribusi={hs.get('class_distribution')}\n"
        f"DERET DATA TERAKHIR:\n{recent_csv}"
    )


def _format_http_error(provider_name: str, status_code: int, body_text: str) -> str:
    snippet = body_text.strip().replace("\n", " ")[:180]
    if status_code in (401, 403):
        return f"Autentikasi {provider_name} gagal (HTTP {status_code}). Periksa API key."
    if status_code == 404:
        return f"Endpoint/model {provider_name} tidak ditemukan (HTTP 404). {snippet}"
    if status_code == 429:
        return f"Kuota {provider_name} terlampaui (HTTP 429). Coba lagi nanti atau ganti provider."
    return f"Gagal menghubungi {provider_name} (HTTP {status_code}): {snippet}"


def _clean_model_output(raw_text: str) -> str:
    """Menghapus blok internal <think>...</think> agar hanya jawaban akhir yang tampil."""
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
    api_key: str = "",
    base_url: Optional[str] = None,
    temperature: float = 0.2,
) -> Iterator[str]:
    """Streaming generator jawaban LLM agar respons muncul instan di UI tanpa menunggu lama."""
    spec = PROVIDERS.get(provider_id)
    if spec is None:
        yield f"Error: Provider tidak dikenal ({provider_id})."
        return

    resolved_key = api_key.strip() or get_env_api_key(provider_id)
    if provider_id == "opencode" and not resolved_key:
        resolved_key = "public"
    if spec.requires_api_key and not resolved_key:
        yield f"Error: API key {spec.name} belum diisi."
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

        # Gemini & Anthropic: panggilan cepat (dengan thinkingBudget=0 untuk Gemini Flash)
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
        yield text if ok else f"Gagal: {text}"
    except requests.exceptions.ConnectionError:
        yield f"Gagal terhubung ke {spec.name} ({resolved_base})."
    except requests.exceptions.Timeout:
        yield f"Waktu tunggu {spec.name} habis. Coba ganti ke model chat yang lebih cepat (mis. llama-3.3-70b-instruct atau gemini-2.5-flash)."
    except Exception as exc:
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
    headers = {"Content-Type": "application/json"}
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
            yield f"Gagal: {_format_http_error(provider_name, resp.status_code, resp.text)}"
            return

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

            # Filter streaming <think>...</think>
            buffer += piece
            while True:
                if in_think:
                    end_idx = buffer.lower().find("</think>")
                    if end_idx == -1:
                        # Tahan sisa teks pendek berjaga tag terpotong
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
                        # Tahan maksimal 7 char terakhir berjaga "<think>" terpotong antar-chunk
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
            yield (
                f"Model {model} tidak menghasilkan teks jawaban akhir (kemungkinan habis di token reasoning). "
                "Pilih model chat reguler seperti meta/llama-3.3-70b-instruct atau gemini-2.5-flash."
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
            yield f"Gagal: {_format_http_error('Ollama', resp.status_code, resp.text)}"
            return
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
    """Mengirim percakapan non-streaming ke provider LLM pilihan."""
    spec = PROVIDERS.get(provider_id)
    if spec is None:
        return False, f"Provider tidak dikenal: {provider_id}"

    resolved_key = api_key.strip() or get_env_api_key(provider_id)
    if provider_id == "opencode" and not resolved_key:
        resolved_key = "public"
    if spec.requires_api_key and not resolved_key:
        return False, f"API key {spec.name} belum diisi."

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
        "system_instruction": {"parts": [{"text": system_prompt}]},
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
            "Pilih model chat reguler seperti meta/llama-3.3-70b-instruct atau gemini-2.5-flash."
        )
    return False, f"Respons {provider_name} kosong."


def test_provider_connection(
    *,
    provider_id: str,
    model: str,
    api_key: str = "",
    base_url: Optional[str] = None,
) -> Tuple[bool, str]:
    """Menguji konektivitas provider LLM dengan permintaan ping ringan."""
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
