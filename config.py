"""Konfigurasi perangkat keras, MQTT, Serial, kelas Karhutla, kontak darurat, dan skema pin Navya Satya."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(BASE_DIR / ".env")

DB_PATH = DATA_DIR / "navya_satya.db"
MODEL_ARTIFACT_PATH = MODELS_DIR / "navya_model.joblib"
MODEL_META_PATH = MODELS_DIR / "navya_model.meta.json"

# Parameter MQTT & Serial sesuai dokumen perangkat Navya Satya
DEFAULT_MQTT_HOST = os.getenv("MQTT_HOST", "broker.hivemq.com")
DEFAULT_MQTT_PORT = int(os.getenv("MQTT_PORT", "1883"))
DEFAULT_ESP32_CLIENT_ID = os.getenv("MQTT_ESP32_CLIENT_ID", "esp32-sic8-navya-ah2zi6")
DEFAULT_MQTT_TOPIC_DATA = os.getenv("MQTT_TOPIC_DATA", "sic8/sic8-navya-ah2zi6/gasmonitor/data")
DEFAULT_MQTT_TOPIC_PRED = os.getenv("MQTT_TOPIC_PRED", "sic8/sic8-navya-ah2zi6/gasmonitor/pred")

DEFAULT_SERIAL_BAUD = 115200
SENSOR_INTERVAL_SEC = 2.0
PREDICTION_TIMEOUT_SEC = 10.0

FEATURE_COLUMNS: List[str] = ["temperature_c", "humidity_pct", "gas_adc"]
TARGET_COLUMN = "label"


@dataclass(frozen=True)
class AlertClassSpec:
    class_id: int
    name: str
    short_code: str
    pred_command: str
    color: str
    bg_tint: str
    border_tint: str
    led_state: str
    led_color: str
    led_blink: bool
    buzzer_state: str
    description: str
    recommended_action: str


ALERT_CLASSES: Dict[int, AlertClassSpec] = {
    0: AlertClassSpec(
        class_id=0,
        name="Aman",
        short_code="AMAN",
        pred_command="PRED:0",
        color="#1E6B47",
        bg_tint="#EAF4EE",
        border_tint="#C3E1D0",
        led_state="LED hijau menyala",
        led_color="green",
        led_blink=False,
        buzzer_state="Mati",
        description="Suhu, kelembapan, dan kadar asap berada pada rentang normal lingkungan hutan.",
        recommended_action="Lanjutkan pemantauan berkala dan pencatatan telemetri normal.",
    ),
    1: AlertClassSpec(
        class_id=1,
        name="Waspada",
        short_code="WASPADA",
        pred_command="PRED:1",
        color="#A15C07",
        bg_tint="#FDF5E6",
        border_tint="#F0D8A8",
        led_state="LED kuning menyala",
        led_color="yellow",
        led_blink=False,
        buzzer_state="Putus-putus",
        description="Udara mengering, suhu meningkat, atau mulai terdeteksi kenaikan ringan pada sensor MQ-2.",
        recommended_action="Periksa tren kenaikan gas dan suhu dalam 5 menit terakhir; siagakan patroli pemantau dan masker N95.",
    ),
    2: AlertClassSpec(
        class_id=2,
        name="Siaga",
        short_code="SIAGA",
        pred_command="PRED:2",
        color="#C2410C",
        bg_tint="#FEF0E8",
        border_tint="#F5C4AA",
        led_state="LED merah menyala",
        led_color="red",
        led_blink=False,
        buzzer_state="Putus-putus",
        description="Konsentrasi asap signifikan disertai kondisi panas/kering yang berpotensi memicu nyala api.",
        recommended_action="Verifikasi lokasi sensor dengan APD lengkap, siapkan APAR/air, dan koordinasikan regu pemadam/BPBD.",
    ),
    3: AlertClassSpec(
        class_id=3,
        name="Bahaya",
        short_code="BAHAYA",
        pred_command="PRED:3",
        color="#B91C1C",
        bg_tint="#FDECEC",
        border_tint="#F2B8B8",
        led_state="LED merah berkedip cepat",
        led_color="red",
        led_blink=True,
        buzzer_state="Menyala terus",
        description="Indikasi kuat asap pekat dan suhu tinggi yang konsisten dengan titik kebakaran hutan aktif.",
        recommended_action="Aktifkan protokol darurat Karhutla segera: hubungi Damkar (113), BPBD/Darurat (112), dan evakuasi melawan arah angin.",
    ),
}

WAITING_STATUS = {
    "name": "Menunggu",
    "short_code": "MENUNGGU",
    "color": "#52525B",
    "bg_tint": "#EFECE6",
    "border_tint": "#D8D4CA",
    "led_state": "Semua LED mati",
    "buzzer_state": "Mati",
    "description": "Belum ada prediksi baru dalam 10 detik terakhir.",
}


@dataclass(frozen=True)
class EmergencyContact:
    id: str
    title: str
    number: str
    role: str
    variant: str  # "danger" | "police" | "medical" | "rescue" | "neutral"


EMERGENCY_CONTACTS: List[EmergencyContact] = [
    EmergencyContact(
        id="damkar",
        title="Pemadam Kebakaran",
        number="113",
        role="Pemadaman titik api & penyelamatan kebakaran",
        variant="danger",
    ),
    EmergencyContact(
        id="polisi",
        title="Polisi (Polri)",
        number="110",
        role="Pengamanan area, penutupan akses & investigasi",
        variant="police",
    ),
    EmergencyContact(
        id="ambulans",
        title="RS / Ambulans PSC",
        number="119",
        role="Evakuasi medis, luka bakar & trauma asap",
        variant="medical",
    ),
    EmergencyContact(
        id="darurat",
        title="Darurat Nasional / BPBD",
        number="112",
        role="Koordinasi bencana terpadu & posko BPBD",
        variant="rescue",
    ),
    EmergencyContact(
        id="basarnas",
        title="Basarnas (SAR)",
        number="115",
        role="Pencarian & evakuasi korban terjebak di hutan",
        variant="neutral",
    ),
]

KARHUTLA_FIELD_CHECKLIST: List[Dict[str, str]] = [
    {
        "judul": "1. Evakuasi & Arah Angin (RACE)",
        "isi": "Jauhi titik api dan bergeraklah menyamping atau melawan arah angin. Tutup hidung/mulut dengan masker N95 atau kain basah jika asap menebal.",
    },
    {
        "judul": "2. Pemadaman Awal (APAR - PASS)",
        "isi": "Hanya untuk api kecil terkendali: Tarik pin (Pull), Arahkan ke pangkal api (Aim), Tekan tuas (Squeeze), Sapukan sisi ke sisi (Sweep) dari jarak 2–3 meter.",
    },
    {
        "judul": "3. P3K Luka Bakar & Asap",
        "isi": "Dinginkan luka bakar dengan air mengalir suhu ruang 15–20 menit (jangan pakai es/odol). Korban sesak asap diposisikan setengah duduk di udara bersih lalu hubungi 119.",
    },
    {
        "judul": "4. Sekat Bakar & Koordinasi",
        "isi": "Bersihkan serasah kering di batas zona aman untuk mencegah perambatan api permukaan, lalu kirim laporan telemetri ke Damkar (113) & Manggala Agni/BPBD (112).",
    },
]

HARDWARE_COMPONENTS = [
    {"komponen": "ESP32 Dev Module (ESP32-D0WD-V3)", "qty": 1, "fungsi": "Mikrokontroler, membaca sensor, komunikasi MQTT/Serial, menggerakkan aktuator"},
    {"komponen": "Sensor DHT11", "qty": 1, "fungsi": "Membaca suhu (C) dan kelembapan relatif (%)"},
    {"komponen": "Sensor Gas/Asap MQ-2", "qty": 1, "fungsi": "Membaca kadar asap/gas sebagai nilai ADC 12-bit (0-4095)"},
    {"komponen": "OLED 128x64 I2C (kuning-biru)", "qty": 1, "fungsi": "Menampilkan status Navya Satya dan pembacaan sensor di perangkat"},
    {"komponen": "LED Hijau, Kuning, Merah", "qty": 3, "fungsi": "Indikator visual tingkat siaga karhutla (Kelas 0-3)"},
    {"komponen": "Buzzer", "qty": 1, "fungsi": "Alarm suara (mati, putus-putus, atau menyala terus)"},
    {"komponen": "Resistor LED 1k ohm", "qty": 3, "fungsi": "Pembatas arus masing-masing LED"},
    {"komponen": "Kabel Jumper", "qty": 20, "fungsi": "Penghubung rangkaian breadboard dan ESP32"},
    {"komponen": "Breadboard MB102", "qty": 1, "fungsi": "Media perakitan rangkaian prototipe"},
    {"komponen": "Kabel USB", "qty": 1, "fungsi": "Catu daya, upload firmware, dan komunikasi Serial 115200 baud"},
]

HARDWARE_PINOUT = [
    {"komponen": "MQ-2 AO", "pin": "GPIO34", "keterangan": "Input analog (ADC 12-bit) langsung ke pin"},
    {"komponen": "DHT11 DATA", "pin": "GPIO33", "keterangan": "Data digital suhu dan kelembapan"},
    {"komponen": "LED Hijau", "pin": "GPIO23", "keterangan": "Output indikator Aman (PRED:0)"},
    {"komponen": "LED Kuning", "pin": "GPIO19", "keterangan": "Output indikator Waspada (PRED:1)"},
    {"komponen": "LED Merah", "pin": "GPIO18", "keterangan": "Output indikator Siaga (PRED:2) / Bahaya berkedip (PRED:3)"},
    {"komponen": "Buzzer", "pin": "GPIO26", "keterangan": "Output alarm suara"},
    {"komponen": "OLED SDA", "pin": "GPIO21", "keterangan": "I2C data, alamat 0x3C (dipindah dari GPIO12)"},
    {"komponen": "OLED SCL", "pin": "GPIO22", "keterangan": "I2C clock (dipindah dari GPIO13)"},
    {"komponen": "MQ-2, DHT11, OLED VCC", "pin": "3V3", "keterangan": "Catu daya aman 3.3V (catatan: sensitivitas MQ-2 di 3V3 lebih rendah dibanding 5V)"},
    {"komponen": "Semua GND", "pin": "GND", "keterangan": "Ground disatukan"},
    {"komponen": "MQ-2 DO", "pin": "Tidak dipakai", "keterangan": "Pembacaan menggunakan pin analog AO"},
]

SIMULATION_PRESETS = {
    "Hutan Normal (Aman)": {"temperature_c": 27.4, "humidity_pct": 74.0, "gas_adc": 380, "jitter": (0.4, 1.5, 25)},
    "Udara Kering & Hangat (Waspada)": {"temperature_c": 33.8, "humidity_pct": 48.0, "gas_adc": 980, "jitter": (0.6, 2.0, 55)},
    "Asap Terdeteksi (Siaga)": {"temperature_c": 38.6, "humidity_pct": 34.0, "gas_adc": 1950, "jitter": (0.8, 2.0, 90)},
    "Titik Api Aktif (Bahaya)": {"temperature_c": 45.2, "humidity_pct": 21.0, "gas_adc": 3180, "jitter": (1.0, 1.8, 120)},
}


def build_emergency_report_text(latest: Optional[Dict[str, Any]], node_id: str = DEFAULT_ESP32_CLIENT_ID) -> str:
    """Menyusun teks laporan insiden Karhutla siap kirim ke Damkar/Polisi/BPBD/RS."""
    if not latest:
        return (
            "[LAPORAN SIAGA KARHUTLA - NAVYA SATYA]\n"
            f"Node Sensor : {node_id}\n"
            "Status      : Menunggu telemetri sensor.\n"
            "Kontak      : Damkar 113 | Polisi 110 | RS/Ambulans 119 | Darurat 112"
        )

    ts = latest.get("timestamp", "-")
    temp = latest.get("temperature_c")
    hum = latest.get("humidity_pct")
    gas = latest.get("gas_adc")
    label = latest.get("predicted_label") or "Belum diklasifikasi"
    conf = latest.get("confidence")
    conf_str = f"{float(conf) * 100:.1f}%" if conf is not None else "-"
    src = str(latest.get("source", "-")).upper()

    return (
        "[LAPORAN DARURAT KARHUTLA - NAVYA SATYA]\n"
        f"Waktu       : {ts}\n"
        f"Node / Kanal: {node_id} ({src})\n"
        f"Status ML   : {label} (Confidence {conf_str})\n"
        f"Suhu Udara  : {float(temp):.1f} °C\n"
        f"Kelembapan  : {float(hum):.1f} %\n"
        f"Gas/Asap MQ2: {int(round(float(gas)))} ADC (skala 0-4095)\n"
        "Tindakan    : Mohon verifikasi lapangan dan kesiapsiagaan tim terkait.\n"
        "Kontak      : Damkar 113 | Polisi 110 | RS/Ambulans 119 | BPBD/Darurat 112"
    )