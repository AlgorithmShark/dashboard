"""Bridge IoT thread-safe untuk MQTT (HiveMQ), USB Serial ESP32, dan Mode Simulasi."""

from __future__ import annotations

import json
import random
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional, Tuple

import paho.mqtt.client as mqtt

from src.config import (
    DEFAULT_ESP32_CLIENT_ID,
    DEFAULT_MQTT_HOST,
    DEFAULT_MQTT_PORT,
    DEFAULT_MQTT_TOPIC_DATA,
    DEFAULT_MQTT_TOPIC_PRED,
    DEFAULT_SERIAL_BAUD,
    PREDICTION_TIMEOUT_SEC,
    SIMULATION_PRESETS,
)
from src.database import init_db, insert_telemetry
from src.ml_engine import (
    PredictionResult,
    load_active_model,
    predict_sample,
)

try:
    import serial
    import serial.tools.list_ports

    SERIAL_AVAILABLE = True
except ImportError:
    serial = None
    SERIAL_AVAILABLE = False


@dataclass
class PacketEvent:
    timestamp: str
    direction: str  # "RX" or "TX"
    transport: str  # "mqtt" | "serial" | "simulation"
    topic_or_port: str
    payload: str


@dataclass
class LatestReading:
    timestamp: str
    received_monotonic: float
    source: str
    temperature_c: float
    humidity_pct: float
    gas_adc: float
    prediction: Optional[PredictionResult]
    actuator_sent: bool
    pred_sent_monotonic: Optional[float] = None


def parse_sensor_payload(raw_text: str) -> Optional[Tuple[float, float, float]]:
    """Mem-parsing payload JSON MQTT atau CSV Serial (suhu,kelembapan,gas_adc)."""
    text = raw_text.strip()
    if not text:
        return None

    if text.startswith("{"):
        try:
            obj = json.loads(text)
            temp = _pick_numeric(obj, ["temperature_c", "temperature", "temp", "suhu", "t"])
            hum = _pick_numeric(obj, ["humidity_pct", "humidity", "hum", "kelembapan", "h"])
            gas = _pick_numeric(obj, ["gas_adc", "gas", "mq2", "mq2_adc", "adc", "g"])
            if temp is not None and hum is not None and gas is not None:
                return (temp, hum, gas)
        except json.JSONDecodeError:
            return None

    parts = [p.strip() for p in text.split(",")]
    if len(parts) >= 3:
        try:
            temp = float(parts[0])
            hum = float(parts[1])
            gas = float(parts[2])
            return (temp, hum, gas)
        except ValueError:
            return None

    return None


def _pick_numeric(obj: Dict[str, Any], keys: List[str]) -> Optional[float]:
    lower_map = {str(k).lower(): v for k, v in obj.items()}
    for k in keys:
        if k in lower_map and lower_map[k] is not None:
            try:
                return float(lower_map[k])
            except (TypeError, ValueError):
                return None
    return None


def list_serial_ports() -> List[Dict[str, str]]:
    if not SERIAL_AVAILABLE:
        return []
    return [{"device": p.device, "description": p.description or p.device} for p in serial.tools.list_ports.comports()]


class IoTBridge:
    """Pengelola koneksi MQTT/Serial/Simulasi + inferensi live dari model .joblib eksternal."""

    def __init__(self) -> None:
        init_db()
        self._lock = threading.RLock()
        self.model_bundle, self.model_error = load_active_model()

        # Konfigurasi MQTT
        self.mqtt_host: str = DEFAULT_MQTT_HOST
        self.mqtt_port: int = DEFAULT_MQTT_PORT
        self.esp32_client_id: str = DEFAULT_ESP32_CLIENT_ID
        self.dashboard_client_id: str = f"dash-navya-{uuid.uuid4().hex[:6]}"
        self.mqtt_topic_data: str = DEFAULT_MQTT_TOPIC_DATA
        self.mqtt_topic_pred: str = DEFAULT_MQTT_TOPIC_PRED
        self.auto_publish_pred: bool = True

        self._mqtt_client: Optional[mqtt.Client] = None
        self.mqtt_status: str = "Terputus"
        self.mqtt_connected: bool = False
        self.mqtt_error: Optional[str] = None

        # Konfigurasi USB Serial
        self._serial_conn: Any = None
        self._serial_stop = threading.Event()
        self._serial_thread: Optional[threading.Thread] = None
        self.serial_port: str = ""
        self.serial_baud: int = DEFAULT_SERIAL_BAUD
        self.serial_connected: bool = False
        self.serial_status: str = "Terputus"
        self.serial_error: Optional[str] = None

        # Telemetry & diagnostics
        self.latest: Optional[LatestReading] = None
        self.rx_count: int = 0
        self.tx_count: int = 0
        self.last_pred_command: Optional[str] = None
        self.last_pred_monotonic: Optional[float] = None
        self.packet_log: Deque[PacketEvent] = deque(maxlen=40)

        # Auto-hubungkan ke broker MQTT default saat aplikasi dimulai agar langsung sinkron dengan ESP32
        self.connect_mqtt(auto_publish_pred=True)

    def reload_model(self, bundle: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        with self._lock:
            if bundle is not None:
                self.model_bundle = bundle
                self.model_error = None
            else:
                self.model_bundle, self.model_error = load_active_model()
            return self.model_bundle

    def unload_model(self) -> None:
        with self._lock:
            self.model_bundle = None
            self.model_error = None

    def _log_packet(self, direction: str, transport: str, target: str, payload: str) -> None:
        ts = datetime.now(timezone.utc).astimezone().strftime("%H:%M:%S")
        self.packet_log.appendleft(
            PacketEvent(
                timestamp=ts,
                direction=direction,
                transport=transport,
                topic_or_port=target,
                payload=payload[:220],
            )
        )

    # ---------------- MQTT ----------------

    def connect_mqtt(
        self,
        *,
        host: Optional[str] = None,
        port: Optional[int] = None,
        topic_data: Optional[str] = None,
        topic_pred: Optional[str] = None,
        auto_publish_pred: Optional[bool] = None,
    ) -> Tuple[bool, str]:
        with self._lock:
            self.disconnect_mqtt()
            if host:
                self.mqtt_host = host.strip()
            if port:
                self.mqtt_port = int(port)
            if topic_data:
                self.mqtt_topic_data = topic_data.strip()
            if topic_pred:
                self.mqtt_topic_pred = topic_pred.strip()
            if auto_publish_pred is not None:
                self.auto_publish_pred = bool(auto_publish_pred)

            self.dashboard_client_id = f"dash-navya-{uuid.uuid4().hex[:6]}"
            self.mqtt_status = "Menghubungkan..."
            self.mqtt_error = None

            try:
                if hasattr(mqtt, "CallbackAPIVersion"):
                    client = mqtt.Client(
                        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
                        client_id=self.dashboard_client_id,
                    )
                else:
                    client = mqtt.Client(client_id=self.dashboard_client_id)

                client.on_connect = self._on_mqtt_connect
                client.on_disconnect = self._on_mqtt_disconnect
                client.on_message = self._on_mqtt_message
                client.reconnect_delay_set(min_delay=1, max_delay=15)

                client.connect_async(self.mqtt_host, self.mqtt_port, keepalive=30)
                client.loop_start()
                self._mqtt_client = client
                return True, f"Menghubungkan ke {self.mqtt_host}:{self.mqtt_port}..."
            except Exception as exc:
                self.mqtt_connected = False
                self.mqtt_status = "Gagal"
                self.mqtt_error = str(exc)
                return False, f"Gagal menginisialisasi MQTT: {exc}"

    def disconnect_mqtt(self) -> None:
        with self._lock:
            if self._mqtt_client is not None:
                try:
                    self._mqtt_client.loop_stop()
                    self._mqtt_client.disconnect()
                except Exception:
                    pass
                self._mqtt_client = None
            self.mqtt_connected = False
            self.mqtt_status = "Terputus"

    def _on_mqtt_connect(self, client: mqtt.Client, userdata: Any, flags: Any, reason_code: Any, properties: Any = None) -> None:
        is_ok = (reason_code == 0) if isinstance(reason_code, int) else (not getattr(reason_code, "is_failure", False))
        with self._lock:
            if is_ok:
                self.mqtt_connected = True
                self.mqtt_status = "Terhubung"
                self.mqtt_error = None
                client.subscribe(self.mqtt_topic_data, qos=0)
            else:
                self.mqtt_connected = False
                self.mqtt_status = "Ditolak"
                self.mqtt_error = f"Kode broker: {reason_code}"

    def _on_mqtt_disconnect(self, client: mqtt.Client, userdata: Any, *args: Any) -> None:
        with self._lock:
            self.mqtt_connected = False
            self.mqtt_status = "Menyambung ulang..." if self._mqtt_client is not None else "Terputus"

    def _on_mqtt_message(self, client: mqtt.Client, userdata: Any, msg: mqtt.MQTTMessage) -> None:
        payload = msg.payload.decode("utf-8", errors="replace").strip()
        with self._lock:
            self._log_packet("RX", "mqtt", msg.topic, payload)
        parsed = parse_sensor_payload(payload)
        if parsed is None:
            return
        temp, hum, gas = parsed
        self.process_reading(
            temperature_c=temp,
            humidity_pct=hum,
            gas_adc=gas,
            source="mqtt",
            send_actuator=self.auto_publish_pred,
        )

    def publish_pred_command(self, pred_command: str, via_mqtt: bool = True, via_serial: bool = True) -> Tuple[bool, str]:
        """Mengirim perintah PRED:0..3 ke ESP32 melalui MQTT dan/atau Serial."""
        sent_channels: List[str] = []
        with self._lock:
            if via_mqtt and self._mqtt_client is not None and self.mqtt_connected:
                info = self._mqtt_client.publish(self.mqtt_topic_pred, pred_command, qos=0)
                if info.rc == mqtt.MQTT_ERR_SUCCESS:
                    sent_channels.append("MQTT")
                    self.tx_count += 1
                    self._log_packet("TX", "mqtt", self.mqtt_topic_pred, pred_command)

            if via_serial and self._serial_conn is not None and self.serial_connected:
                try:
                    self._serial_conn.write(f"{pred_command}\n".encode("utf-8"))
                    self._serial_conn.flush()
                    sent_channels.append("Serial")
                    self.tx_count += 1
                    self._log_packet("TX", "serial", self.serial_port, pred_command)
                except Exception as exc:
                    self.serial_error = str(exc)

            if sent_channels:
                self.last_pred_command = pred_command
                self.last_pred_monotonic = time.monotonic()
                return True, f"{pred_command} terkirim via {', '.join(sent_channels)}"
            return False, "Tidak ada kanal MQTT atau Serial yang sedang terhubung."

    # ---------------- USB SERIAL ----------------

    def connect_serial(self, port: str, baud: int = DEFAULT_SERIAL_BAUD) -> Tuple[bool, str]:
        if not SERIAL_AVAILABLE:
            return False, "Library pyserial belum terpasang."
        with self._lock:
            self.disconnect_serial()
            try:
                conn = serial.Serial(port=port, baudrate=int(baud), timeout=1.0)
                self._serial_conn = conn
                self.serial_port = port
                self.serial_baud = int(baud)
                self.serial_connected = True
                self.serial_status = f"Terhubung ({port})"
                self.serial_error = None
                self._serial_stop.clear()
                self._serial_thread = threading.Thread(target=self._serial_loop, daemon=True)
                self._serial_thread.start()
                return True, f"Terhubung ke Serial {port} ({baud} baud)."
            except Exception as exc:
                self.serial_connected = False
                self.serial_status = "Gagal"
                self.serial_error = str(exc)
                return False, f"Gagal membuka port {port}: {exc}"

    def disconnect_serial(self) -> None:
        with self._lock:
            self._serial_stop.set()
            if self._serial_conn is not None:
                try:
                    self._serial_conn.close()
                except Exception:
                    pass
                self._serial_conn = None
            self.serial_connected = False
            self.serial_status = "Terputus"

    def _serial_loop(self) -> None:
        while not self._serial_stop.is_set():
            conn = self._serial_conn
            if conn is None or not conn.is_open:
                break
            try:
                raw_bytes = conn.readline()
                if not raw_bytes:
                    continue
                line = raw_bytes.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                with self._lock:
                    self._log_packet("RX", "serial", self.serial_port, line)
                parsed = parse_sensor_payload(line)
                if parsed is not None:
                    temp, hum, gas = parsed
                    self.process_reading(
                        temperature_c=temp,
                        humidity_pct=hum,
                        gas_adc=gas,
                        source="serial",
                        send_actuator=self.auto_publish_pred,
                    )
            except Exception as exc:
                with self._lock:
                    self.serial_error = str(exc)
                    self.serial_connected = False
                    self.serial_status = "Terputus"
                break

    # ---------------- CORE INFERENCE PIPELINE ----------------

    def process_reading(
        self,
        *,
        temperature_c: float,
        humidity_pct: float,
        gas_adc: float,
        source: str,
        send_actuator: bool = False,
    ) -> LatestReading:
        """Pipeline inti: Data Sensor -> Model .joblib -> Kirim PRED ke ESP32 -> Simpan SQLite."""
        now_iso = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        now_mono = time.monotonic()

        with self._lock:
            self.rx_count += 1
            prediction: Optional[PredictionResult] = None
            actuator_sent = False

            if self.model_bundle is not None:
                try:
                    prediction = predict_sample(self.model_bundle, temperature_c, humidity_pct, gas_adc)
                    self.model_error = None
                except Exception as exc:
                    self.model_error = f"Error inferensi model: {exc}"
                    prediction = None

            if prediction is not None and send_actuator:
                ok, _ = self.publish_pred_command(
                    prediction.pred_command,
                    via_mqtt=(source == "mqtt" or self.mqtt_connected),
                    via_serial=(source == "serial" or self.serial_connected),
                )
                actuator_sent = ok

            pred_mono = now_mono if (prediction is not None and (actuator_sent or source == "simulation")) else self.last_pred_monotonic
            if prediction is not None and source == "simulation":
                self.last_pred_command = prediction.pred_command
                self.last_pred_monotonic = now_mono

            reading = LatestReading(
                timestamp=now_iso,
                received_monotonic=now_mono,
                source=source,
                temperature_c=round(float(temperature_c), 2),
                humidity_pct=round(float(humidity_pct), 2),
                gas_adc=round(float(gas_adc), 1),
                prediction=prediction,
                actuator_sent=actuator_sent,
                pred_sent_monotonic=pred_mono,
            )
            self.latest = reading

            if source == "simulation":
                payload_preview = json.dumps(
                    {
                        "temperature_c": reading.temperature_c,
                        "humidity_pct": reading.humidity_pct,
                        "gas_adc": int(round(reading.gas_adc)),
                    }
                )
                self._log_packet("RX", "simulation", "simulator", payload_preview)

        insert_telemetry(
            source=source,
            temperature_c=reading.temperature_c,
            humidity_pct=reading.humidity_pct,
            gas_adc=reading.gas_adc,
            predicted_class=prediction.class_id if prediction else None,
            predicted_label=prediction.label if prediction else None,
            confidence=prediction.confidence if prediction else None,
            probabilities=prediction.probabilities if prediction else None,
            pred_command=prediction.pred_command if prediction else None,
            actuator_sent=actuator_sent,
            timestamp=now_iso,
        )
        return reading

    def emit_simulated_reading(
        self,
        *,
        preset_name: Optional[str] = None,
        temperature_c: Optional[float] = None,
        humidity_pct: Optional[float] = None,
        gas_adc: Optional[float] = None,
        forward_to_hardware: bool = False,
    ) -> LatestReading:
        if preset_name and preset_name in SIMULATION_PRESETS:
            spec = SIMULATION_PRESETS[preset_name]
            t_jit, h_jit, g_jit = spec["jitter"]
            t_val = max(15.0, min(65.0, spec["temperature_c"] + random.uniform(-t_jit, t_jit)))
            h_val = max(10.0, min(95.0, spec["humidity_pct"] + random.uniform(-h_jit, h_jit)))
            g_val = max(50.0, min(4095.0, spec["gas_adc"] + random.uniform(-g_jit, g_jit)))
        else:
            t_val = float(temperature_c if temperature_c is not None else 28.0)
            h_val = float(humidity_pct if humidity_pct is not None else 70.0)
            g_val = float(gas_adc if gas_adc is not None else 400.0)

        return self.process_reading(
            temperature_c=t_val,
            humidity_pct=h_val,
            gas_adc=g_val,
            source="simulation",
            send_actuator=forward_to_hardware,
        )

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            now_mono = time.monotonic()
            age_sec: Optional[float] = None
            is_waiting = True
            if self.latest is not None:
                age_sec = max(0.0, now_mono - self.latest.received_monotonic)
                is_waiting = age_sec > PREDICTION_TIMEOUT_SEC

            return {
                "mqtt_connected": self.mqtt_connected,
                "mqtt_status": self.mqtt_status,
                "mqtt_error": self.mqtt_error,
                "mqtt_host": self.mqtt_host,
                "mqtt_port": self.mqtt_port,
                "mqtt_topic_data": self.mqtt_topic_data,
                "mqtt_topic_pred": self.mqtt_topic_pred,
                "esp32_client_id": self.esp32_client_id,
                "dashboard_client_id": self.dashboard_client_id,
                "auto_publish_pred": self.auto_publish_pred,
                "serial_connected": self.serial_connected,
                "serial_status": self.serial_status,
                "serial_port": self.serial_port,
                "serial_baud": self.serial_baud,
                "serial_error": self.serial_error,
                "model_loaded": self.model_bundle is not None,
                "model_error": self.model_error,
                "model_meta": self.model_bundle.get("meta", {}) if self.model_bundle else {},
                "latest": self.latest,
                "age_sec": age_sec,
                "is_waiting": is_waiting,
                "rx_count": self.rx_count,
                "tx_count": self.tx_count,
                "last_pred_command": self.last_pred_command,
                "packet_log": list(self.packet_log),
            }
