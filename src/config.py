"""Konfigurasi perangkat keras, MQTT, Serial, kelas Karhutla, dan skema pin Navya Satya."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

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
        recommended_action="Periksa tren kenaikan gas dan suhu dalam 5 menit terakhir; siagakan patroli pemantau.",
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
        recommended_action="Verifikasi lokasi sensor secara langsung, koordinasikan regu pemadam, dan pantau arah angin.",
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
        recommended_action="Aktifkan protokol darurat karhutla segera; jangan bergantung pada AI semata untuk evakuasi.",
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
