"""Penyimpanan SQLite untuk log telemetri sensor, hasil prediksi ML, dan skenario pengujian."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.config import DB_PATH


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS telemetry_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                source TEXT NOT NULL,
                temperature_c REAL NOT NULL,
                humidity_pct REAL NOT NULL,
                gas_adc REAL NOT NULL,
                predicted_class INTEGER,
                predicted_label TEXT,
                confidence REAL,
                probabilities_json TEXT,
                pred_command TEXT,
                actuator_sent INTEGER DEFAULT 0
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_telemetry_ts
            ON telemetry_logs (timestamp DESC)
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS test_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                scenario_name TEXT NOT NULL,
                input_summary TEXT NOT NULL,
                expected_class INTEGER,
                predicted_class INTEGER,
                predicted_label TEXT,
                confidence REAL,
                actuator_expected TEXT,
                passed INTEGER NOT NULL,
                notes TEXT
            )
            """
        )
        conn.commit()


def insert_telemetry(
    *,
    source: str,
    temperature_c: float,
    humidity_pct: float,
    gas_adc: float,
    predicted_class: Optional[int],
    predicted_label: Optional[str],
    confidence: Optional[float],
    probabilities: Optional[Dict[str, float]],
    pred_command: Optional[str],
    actuator_sent: bool = False,
    timestamp: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> int:
    ts = timestamp or datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    probs_json = json.dumps(probabilities) if probabilities is not None else None
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO telemetry_logs (
                timestamp, source, temperature_c, humidity_pct, gas_adc,
                predicted_class, predicted_label, confidence, probabilities_json,
                pred_command, actuator_sent
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                source,
                float(temperature_c),
                float(humidity_pct),
                float(gas_adc),
                predicted_class,
                predicted_label,
                float(confidence) if confidence is not None else None,
                probs_json,
                pred_command,
                1 if actuator_sent else 0,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def fetch_recent_telemetry(limit: int = 200, source: Optional[str] = None, db_path: Path = DB_PATH) -> pd.DataFrame:
    query = "SELECT * FROM telemetry_logs"
    params: List[Any] = []
    if source and source != "all":
        query += " WHERE source = ?"
        params.append(source)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(int(limit))

    with _connect(db_path) as conn:
        df = pd.read_sql_query(query, conn, params=params)

    if not df.empty:
        df = df.iloc[::-1].reset_index(drop=True)
    return df


def fetch_latest_telemetry(db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM telemetry_logs ORDER BY id DESC LIMIT 1").fetchone()
    if row is None:
        return None
    data = dict(row)
    if data.get("probabilities_json"):
        try:
            data["probabilities"] = json.loads(data["probabilities_json"])
        except json.JSONDecodeError:
            data["probabilities"] = {}
    else:
        data["probabilities"] = {}
    return data


def get_telemetry_summary(limit: int = 100, db_path: Path = DB_PATH) -> Dict[str, Any]:
    df = fetch_recent_telemetry(limit=limit, db_path=db_path)
    if df.empty:
        return {"count": 0}

    label_counts = df["predicted_label"].dropna().value_counts().to_dict()
    return {
        "count": int(len(df)),
        "first_timestamp": str(df["timestamp"].iloc[0]),
        "last_timestamp": str(df["timestamp"].iloc[-1]),
        "temperature_c": {
            "min": round(float(df["temperature_c"].min()), 2),
            "avg": round(float(df["temperature_c"].mean()), 2),
            "max": round(float(df["temperature_c"].max()), 2),
        },
        "humidity_pct": {
            "min": round(float(df["humidity_pct"].min()), 2),
            "avg": round(float(df["humidity_pct"].mean()), 2),
            "max": round(float(df["humidity_pct"].max()), 2),
        },
        "gas_adc": {
            "min": round(float(df["gas_adc"].min()), 1),
            "avg": round(float(df["gas_adc"].mean()), 1),
            "max": round(float(df["gas_adc"].max()), 1),
        },
        "class_distribution": label_counts,
    }


def clear_telemetry(db_path: Path = DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM telemetry_logs")
        conn.commit()


def insert_test_run(
    *,
    scenario_name: str,
    input_summary: str,
    expected_class: int,
    predicted_class: int,
    predicted_label: str,
    confidence: float,
    actuator_expected: str,
    passed: bool,
    notes: str = "",
    db_path: Path = DB_PATH,
) -> int:
    ts = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO test_runs (
                timestamp, scenario_name, input_summary, expected_class,
                predicted_class, predicted_label, confidence, actuator_expected,
                passed, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                scenario_name,
                input_summary,
                int(expected_class),
                int(predicted_class),
                predicted_label,
                float(confidence),
                actuator_expected,
                1 if passed else 0,
                notes,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def fetch_test_runs(limit: int = 100, db_path: Path = DB_PATH) -> pd.DataFrame:
    with _connect(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM test_runs ORDER BY id DESC LIMIT ?",
            conn,
            params=[int(limit)],
        )


def clear_test_runs(db_path: Path = DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM test_runs")
        conn.commit()
